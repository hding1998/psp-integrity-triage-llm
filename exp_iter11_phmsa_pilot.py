# -*- coding: utf-8 -*-
"""路径 2 小试（迭代实验 11）：Tev1 在真实自由长文本能源事故库上的冷启动少样本对照。

数据：PHMSA 天然气输送与采集管道事故（2010-01 至今，2,085 起），NARRATIVE 为运营方自由撰写的事故叙述
      （中位 167 词），标签为调查确定的 8 类原因 CAUSE。
任务：从叙述文本判断原因类别；按年份做 Out-of-Time 划分（≤2021 为训练池，≥2022 为测试），
      训练池只抽 N_POOL 条，考察 n ∈ {25,50,100,200,300} 的冷启动学习曲线。
代价（预注册，见 cost_matrix.json）：管道完整性威胁类（开挖损坏 / 腐蚀 / 管材焊缝缺陷）被漏判为非威胁类代价 5，
      反向误判代价 1，威胁类内部互判 0.5，其余误判 1。
对照（全部吃同一段输入：叙述前 150 词）：
  Tev1-0.8B 零样本（n=0 可用）、+ 校准、+ 少量标签；TF-IDF(词+字符 n-gram)+LR；MiniLM 句向量+LR/TabPFN；多数类。
止损门（先定后跑）：Tev1 相关方法须在 n ≤ 100 时相对最强文本基线有统计显著优势（多数种子上自助 CI 不含 0），
      否则判定"自由文本主场也不能翻盘"，退回路径 1。

用法：
  python exp_iter11_phmsa_pilot.py prep
  python exp_iter11_phmsa_pilot.py s1 --variant zs        # Tev1 推理，先测试集后训练池，断点续传
  python exp_iter11_phmsa_pilot.py text                    # 文本基线
  python exp_iter11_phmsa_pilot.py eval [--variant zs,fs8]
产出：runs/pilot_phmsa/{pilot_frame.csv, cost_matrix.json, s1_*.jsonl, feat_*, pilot_text_metrics.csv,
                        pilot_s1_metrics.csv, pilot_tests.csv}
"""
import argparse
import json
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, load_npz, save_npz
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg  # noqa: E402
import tridec_gcr as gcr  # noqa: E402

RAW = os.path.join("data", "raw", "phmsa_gtg", "incident_gas_transmission_gathering_jan2010_present.txt")
OUT = os.path.join(cfg.RUNS_DIR, "pilot_phmsa")
CLASSES = ["EXCAVATION DAMAGE", "CORROSION FAILURE", "MATERIAL FAILURE OF PIPE OR WELD", "EQUIPMENT FAILURE",
           "NATURAL FORCE DAMAGE", "INCORRECT OPERATION", "OTHER OUTSIDE FORCE DAMAGE", "OTHER INCIDENT CAUSE"]
SHORT = ["EXC", "CORR", "MAT", "EQF", "NFD", "IO", "OSF", "OTH"]
INTEGRITY = {0, 1, 2}
MAX_WORDS, N_TEST, N_POOL, TEST_FROM = 300, 300, 300, 2022
TRAIN_SIZES, SEEDS, B = (25, 50, 100, 200, 300), (42, 123, 2024), 1000
M_S1 = cfg.M_S1_SMALL
K = len(CLASSES)
warnings.filterwarnings("ignore", category=FutureWarning)


# ------------------------------------------------------------------ task definition
def cost_matrix():
    C = np.ones((K, K))
    for y in range(K):
        for p in range(K):
            if y == p:
                C[y, p] = 0.0
            elif y in INTEGRITY and p in INTEGRITY:
                C[y, p] = 0.5
            elif y in INTEGRITY:
                C[y, p] = 5.0
    return C


def _load_raw():
    d = pd.read_csv(RAW, sep="\t", encoding="cp1252", low_memory=False, quoting=3, dtype=str)
    d.columns = [c.strip() for c in d.columns]
    return d.loc[:, ~d.columns.str.startswith("Unnamed")]


def _state(text, n_words=MAX_WORDS):
    return " ".join(re.sub(r"\s+", " ", str(text)).split()[:n_words])


def _sub(pool, n, seed):
    """从训练池按类别比例抽 n 条（嵌套子集口径：同一 seed 下 n 越大包含越多）。"""
    return pool.groupby("y", group_keys=False).apply(lambda g: g.sample(max(1, round(n * len(g) / len(pool))), random_state=seed))


def prep():
    os.makedirs(OUT, exist_ok=True)
    raw = _load_raw()
    d = raw[raw["NARRATIVE"].fillna("").str.split().str.len() >= 20].copy()
    d = d[d["CAUSE"].isin(CLASSES)]
    d["year"] = d["IYEAR"].astype(int)
    d["sample_id"] = "PHMSA-" + d["IYEAR"] + "-" + d["REPORT_NUMBER"].str.strip()
    assert d["sample_id"].is_unique
    d["y"] = d["CAUSE"].map({c: i for i, c in enumerate(CLASSES)})
    d["state"] = d["NARRATIVE"].map(_state)
    d["nw_full"] = d["NARRATIVE"].str.split().str.len()
    test_all, pool_all = d[d.year >= TEST_FROM], d[d.year < TEST_FROM]
    test = test_all.groupby("y", group_keys=False).apply(lambda g: g.sample(
        max(1, round(N_TEST * len(g) / len(test_all))), random_state=cfg.GLOBAL_SEED))
    pool = pool_all.groupby("y", group_keys=False).apply(lambda g: g.sample(
        max(1, round(N_POOL * len(g) / len(pool_all))), random_state=cfg.GLOBAL_SEED))
    frame = pd.concat([test.assign(split="test"), pool.assign(split="pool")])
    cols = ["sample_id", "split", "year", "y", "nw_full", "state"]
    frame[cols].to_csv(os.path.join(OUT, "pilot_frame.csv"), index=False)
    json.dump({"classes": CLASSES, "integrity_threat_classes": [SHORT[i] for i in sorted(INTEGRITY)], "cost": cost_matrix().tolist(),
               "rationale": ["漏判管道完整性威胁类（开挖/腐蚀/管材焊缝）为非威胁类 = 5：会错过必须的开挖复核与完整性检测",
                             "把非威胁类误判为威胁类 = 1：多一次不必要的检测",
                             "威胁类内部互判 = 0.5：仍会触发检测，只是处置方式不同", "其余误判 = 1"],
               "split": {"test_year_from": TEST_FROM, "n_test": int(len(test)), "n_pool": int(len(pool)),
                         "eligible_rows": int(len(d)), "raw_rows": int(len(raw))},
               "input": f"narrative first {MAX_WORDS} words, identical for every method",
               "train_sizes": list(TRAIN_SIZES), "seeds": list(SEEDS),
               "gate": "Tev1-based method must beat the strongest text baseline with bootstrap CI excluding 0 at n<=100 on most seeds",
               "registered_at": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(OUT, "cost_matrix.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("rows kept", len(d), "of", len(raw), "| test", len(test), "pool", len(pool))
    print(pd.DataFrame({"short": SHORT, "test": test.y.value_counts().sort_index().to_numpy(),
                        "pool": pool.y.value_counts().sort_index().to_numpy()}).to_string(index=False))
    print("state words (frame):", frame.state.str.split().str.len().describe().round(1).to_dict())
    print("share of narratives truncated by MAX_WORDS:", round(float((frame.nw_full > MAX_WORDS).mean()), 3))


# ------------------------------------------------------------------ Tev1 System-1
def _read_jsonl(path):
    out = []
    for l in open(path, encoding="utf-8"):
        if not l.strip():
            continue
        try:
            out.append(json.loads(l))
        except ValueError:      # 进程被中断时可能留下半行
            continue
    return out


def questions():
    return {
        "cause_category": {
            "type": "choice", "options": CLASSES,
            "criteria": {
                "EXCAVATION DAMAGE": "Dig-in or excavation by third party or operator hitting the pipe",
                "CORROSION FAILURE": "Pipe or weld degraded by corrosion, rust, pitting",
                "MATERIAL FAILURE OF PIPE OR WELD": "Defect in pipe, weld or seam originating in manufacture or construction",
                "EQUIPMENT FAILURE": "Malfunction of valve, compressor, regulator, instrumentation or other equipment",
                "NATURAL FORCE DAMAGE": "Weather, earth movement, flood, lightning, temperature or heavy rain",
                "INCORRECT OPERATION": "Operator or controller procedural error",
                "OTHER OUTSIDE FORCE DAMAGE": "Vehicle, fire, electrical arcing or other external force not from excavation or weather",
                "OTHER INCIDENT CAUSE": "None of the above"},
            "instructions": "What is the root cause category of this natural gas transmission pipeline incident report?"},
        "is_excavation": {"type": "noul", "criteria": {"description": "Excavation or digging struck the pipeline"},
                          "instructions": "Did excavation or digging equipment strike the pipeline?"},
        "is_corrosion": {"type": "noul", "criteria": {"description": "Corrosion degraded the pipe or weld"},
                         "instructions": "Did corrosion or rust degrade the pipe or weld?"},
        "is_pipe_defect": {"type": "noul", "criteria": {"description": "Pipe, weld or seam defect"},
                           "instructions": "Was a pipe, weld or seam defect the failure origin?"},
        "is_equipment_fault": {"type": "noul", "criteria": {"description": "Equipment or component malfunction"},
                               "instructions": "Did a valve, compressor, regulator or instrument malfunction?"},
        "integrity_urgency": {"type": "score", "criteria": ["Low", "Moderate", "High", "Critical"],
                              "instructions": "Rate how strongly this incident indicates a pipe integrity threat needing dig or inspection."},
    }


NOUL = ("is_excavation", "is_corrosion", "is_pipe_defect", "is_equipment_fault")
SCORE = "integrity_urgency"


def _shots(pool):
    ex = pool.groupby("y", group_keys=False).apply(lambda g: g.sample(1, random_state=cfg.GLOBAL_SEED))
    return "\n".join(f"Example {i + 1}: report: {' '.join(str(s).split()[:60])} -> cause: {CLASSES[int(y)]}"
                     for i, (s, y) in enumerate(zip(ex.state, ex.y)))


def run_s1(variant):
    import httpx
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    frame = pd.concat([frame[frame.split == "test"], frame[frame.split == "pool"]])
    prefix = ""
    if variant == "fs8":
        prefix = _shots(frame[frame.split == "pool"]) + "\n\n"      # 只用训练池的带标签示例
    elif variant != "zs":
        raise SystemExit(f"unknown variant {variant}")
    ck_path = os.path.join(OUT, f"s1_{variant}.jsonl")
    done = set()
    if os.path.exists(ck_path):
        done = {r["sample_id"] for r in _read_jsonl(ck_path) if not r.get("error")}
    todo = frame[~frame.sample_id.isin(done)]
    # 顺序：测试集 → 训练池中属于各 seed 的 n<=100 子集的样本 → 其余训练池（止损门可提前评估）
    early = set()
    for sd in SEEDS:
        early |= set(_sub(frame[frame.split == "pool"], 100, sd).sample_id)
    rank = np.where(todo.split == "test", 0, np.where(todo.sample_id.isin(early), 1, 2))
    todo = todo.iloc[np.argsort(rank, kind="stable")]
    print(f"[s1|{variant}] total={len(frame)} done={len(done)} todo={len(todo)}", flush=True)
    q = questions()
    with httpx.Client(trust_env=False, timeout=600) as client, open(ck_path, "a", encoding="utf-8") as f:
        for k, (_, row) in enumerate(todo.iterrows()):
            state = prefix + row.state if prefix else row.state
            rec = {"sample_id": row.sample_id, "variant": variant, "model": M_S1, "split": row.split}
            for attempt in range(3):
                t = time.time()
                try:
                    r = client.post(f"{cfg.OLLAMA_BASE}/v1/systemone",
                                    json={"model": M_S1, "state": state, "questions": q})
                    if r.status_code == 200:
                        j = r.json()
                        rec.update(answers=j.get("answers", {}), usage=j.get("usage"), latency_s=round(time.time() - t, 2),
                                   state_words=len(state.split()))
                        break
                    rec["error"] = f"http {r.status_code}"
                except Exception as e:  # noqa: BLE001
                    rec["error"] = repr(e)[:200]
                time.sleep(5 * (attempt + 1))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (k + 1) % 20 == 0:
                print(f"[s1|{variant}] {k + 1}/{len(todo)} last={rec.get('latency_s')}s err={rec.get('error')}", flush=True)
    print("S1_DONE", flush=True)


def load_s1(variant):
    """→ DataFrame(sample_id, y, split, P(8), 4 个 noul, 1 个 score, latency)。只含有有效回答的样本。"""
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str}).set_index("sample_id")
    latest = {}
    for r in _read_jsonl(os.path.join(OUT, f"s1_{variant}.jsonl")):
        if not r.get("error"):
            latest[r["sample_id"]] = r
    recs = list(latest.values())
    rows = []
    for r in recs:
        a = r.get("answers") or {}
        ch = a.get("cause_category", {}).get("probabilities") or {}
        p = np.array([float(ch.get(c, 0.0)) for c in CLASSES])
        if p.sum() <= 0:
            continue
        nou = [a.get(k, {}).get("noul") for k in NOUL]
        lv = a.get(SCORE, {})
        sc = lv.get("score")
        c5 = [float(v) if v is not None else np.nan for v in nou] + \
             [float(sc) / max(len(lv.get("probabilities") or {}) - 1, 1) if sc is not None else np.nan]
        rows.append({"sample_id": r["sample_id"], "y": int(frame.loc[r["sample_id"], "y"]),
                     "split": frame.loc[r["sample_id"], "split"], "latency_s": r.get("latency_s"),
                     **{f"p{i}": v for i, v in enumerate(p / p.sum())}, **{f"c{i}": v for i, v in enumerate(c5)}})
    d = pd.DataFrame(rows)
    return d, d[[f"p{i}" for i in range(K)]].to_numpy(float), d[[f"c{i}" for i in range(5)]].to_numpy(float)


# ------------------------------------------------------------------ metrics
METRIC_COLS = ["acc_bayes", "macro_f1_bayes", "acc_argmax", "macro_f1_argmax", "bal_acc", "cost", "nll", "brier"]


def _f1(y, yh, k):
    tp = int(((yh == k) & (y == k)).sum())
    fp, fn = int(((yh == k) & (y != k)).sum()), int(((yh != k) & (y == k)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def _macro_f1(y, yh):
    return float(np.nanmean([_f1(y, yh, k) for k in range(K)]))


def metrics(y, P, C):
    P = P / P.sum(1, keepdims=True)
    yh = np.argmin(P @ C, axis=1)
    Pp = np.clip(P, 1e-9, None)
    rec = np.array([np.nan if not (y == k).any() else float((yh[y == k] == k).mean()) for k in range(K)])
    ya = P.argmax(1)
    return {"acc_bayes": float((yh == y).mean()), "macro_f1_bayes": _macro_f1(y, yh), "bal_acc": float(np.nanmean(rec)),
            "acc_argmax": float((ya == y).mean()), "macro_f1_argmax": _macro_f1(y, ya),
            "cost": float(C[y, yh].mean() / C.max()),
            "nll": float(-np.log(Pp[np.arange(len(y)), y]).mean()),
            "brier": float(((P - np.eye(K)[y]) ** 2).sum(1).mean())}


def boot_diff(y, Pa, Pb, C, seed=42):
    """a − b 的配对自助区间（代价、准确率、宏 F1；负数 = a 更好）。"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (B, len(y)))
    ya, yb = np.argmin(Pa @ C, axis=1), np.argmin(Pb @ C, axis=1)
    ca, cb = C[y, ya] / C.max(), C[y, yb] / C.max()      # 与 metrics() 同一 [0,1] 刻度
    fa, fb = (ya == y).astype(float), (yb == y).astype(float)
    out = {}
    for name, va, vb in (("cost", ca, cb), ("acc", fa, fb)):
        d = va[idx].mean(1) - vb[idx].mean(1)
        out[name] = (float(d.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)))
    d = np.array([_macro_f1(y[i], ya[i]) - _macro_f1(y[i], yb[i]) for i in idx])
    out["macro_f1"] = (float(d.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)))
    return out


def full_probs(P, classes):
    out = np.full((P.shape[0], K), 1e-6)
    for j, c in enumerate(classes):
        out[:, int(c)] = P[:, j]
    return out / out.sum(1, keepdims=True)


def join(X, A):
    return hstack([X, csr_matrix(np.nan_to_num(A, nan=0.5))]).tocsr() if hasattr(X, "tocsc") else \
        np.hstack([X, np.nan_to_num(A, nan=0.5)])


# ------------------------------------------------------------------ zero-training keyword rules
# classname: 只用类别名本身的词干（对应 D1 上"1 行规则"的质疑）；lexicon: 少量通用领域词
RULES = {
    "rule classname": {0: ("excavat",), 1: ("corros",), 2: ("material", "weld"), 3: ("equipment",),
                       4: ("natural force", "flood", "weather"), 5: ("incorrect", "operation"), 6: ("outside force",),
                       7: ("other cause",)},
    "rule lexicon": {0: ("excavat", "dig-in", "dig in", "backhoe", "struck the pipe", "hit the pipe", "third party"),
                     1: ("corros", "rust", "pitting", "disbond"),
                     2: ("weld", "seam", "manufactur", "hook crack", "lack of fusion", "material failure", "pipe defect"),
                     3: ("valve", "compressor", "regulator", "gasket", "o-ring", "seal", "pump", "instrument", "fitting", "flange", "equipment"),
                     4: ("flood", "lightning", "landslide", "earth movement", "mudslide", "erosion", "weather", "heavy rain", "hurricane", "freez", "natural force"),
                     5: ("operator error", "procedure", "inadvertent", "human error", "incorrect", "operational error"),
                     6: ("vehicle", "fire", "arcing", "electrical contact", "outside force", "blasting", "vandal"),
                     7: ("vandal", "unknown cause", "undetermined")},
}


def rule_probs(states, lex):
    S = np.array([[sum(str(t).lower().count(k) for k in lex[c]) for c in range(K)] for t in states], dtype=float)
    E = np.exp(S - S.max(1, keepdims=True))
    return E / E.sum(1, keepdims=True)


def rule_rows(states, y, C):
    rows = []
    for name, lex in RULES.items():
        rows.append({"method": name, "n_train": 0, "seed": 0, **metrics(y, rule_probs(states, lex), C)})
    return rows


def hindsight_audit(frame):
    """叙述文本里直接出现真实类别词干的样本比例（PHMSA 叙述含事后调查结论，任务口径是自动定因而非事前预测）。"""
    lex = RULES["rule classname"]
    rows = []
    for split, g in frame.groupby("split"):
        hit = np.array([str(t).lower().count(lex[int(yy)][0]) > 0 for t, yy in zip(g.state, g.y)])
        rows.append({"split": split, "n": len(g), "share_text_names_true_class": float(hit.mean()),
                     **{f"share_{SHORT[k]}": float(hit[g.y.to_numpy() == k].mean()) if (g.y == k).any() else np.nan for k in range(K)}})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "pilot_keyword_audit.csv"), index=False)
    print("[audit] 叙述中直接出现真实类别词干的比例：\n" + d.round(3).to_string(index=False), flush=True)
    return d


# ------------------------------------------------------------------ text baselines
EXT = {"tfidf": "npz", "minilm": "npy"}


def _build_text_features(test, pool, want="tfidf"):
    if want == "tfidf":
        _tfidf_features(test, pool)
    if want == "minilm":
        _minilm_features(test, pool)


def _tfidf_features(test, pool):
    from sklearn.feature_extraction.text import TfidfVectorizer
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=50000, sublinear_tf=True)
    save_npz(os.path.join(OUT, "feat_tfidf_pool.npz"), hstack([w.fit_transform(pool.state), c.fit_transform(pool.state)]).tocsr())
    save_npz(os.path.join(OUT, "feat_tfidf_test.npz"), hstack([w.transform(test.state), c.transform(test.state)]).tocsr())
def _minilm_features(test, pool):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from sentence_transformers import SentenceTransformer
        local = os.path.join(OUT, "minilm")      # 库自带下载器在该网络下会挂起；优先用 curl 直下的本地副本
        m = SentenceTransformer(local if os.path.exists(os.path.join(local, "model.safetensors")) else "sentence-transformers/all-MiniLM-L6-v2")

        def embed(texts):  # 编码器窗口约 190 词：分段编码后平均，覆盖全部输入
            chunks, spans = [], []
            for t in texts:
                w = t.split()
                parts = [" ".join(w[i:i + 150]) for i in range(0, len(w), 150)] or [""]
                spans.append((len(chunks), len(chunks) + len(parts)))
                chunks += parts
            e = m.encode(chunks, batch_size=64, show_progress_bar=False)
            return np.array([e[a:b].mean(0) for a, b in spans])

        np.save(os.path.join(OUT, "feat_minilm_pool.npy"), embed(pool.state.tolist()))
        np.save(os.path.join(OUT, "feat_minilm_test.npy"), embed(test.state.tolist()))
    except Exception as e:  # noqa: BLE001
        print("[text] MiniLM unavailable:", repr(e)[:200], flush=True)


def _load_text_features(kind):
    if kind == "tfidf":
        return load_npz(os.path.join(OUT, "feat_tfidf_pool.npz")), load_npz(os.path.join(OUT, "feat_tfidf_test.npz"))
    return np.load(os.path.join(OUT, "feat_minilm_pool.npy")), np.load(os.path.join(OUT, "feat_minilm_test.npy"))


def run_text(feats=("tfidf", "minilm")):
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    C = cost_matrix()
    test, pool = frame[frame.split == "test"], frame[frame.split == "pool"]
    yte, ypool = test.y.to_numpy(int), pool.y.to_numpy(int)
    for kind in feats:
        if not os.path.exists(os.path.join(OUT, f"feat_{kind}_pool.{EXT[kind]}")):
            _build_text_features(test, pool, kind)
    rows = []
    for kind in feats:
        try:
            Xp, Xt = _load_text_features(kind)
        except Exception as e:  # noqa: BLE001
            print(f"[text] {kind} unavailable: {e!r}", flush=True)
            continue
        krows = []
        models = {"LR": (lambda: _FitLR())}
        if kind == "minilm":
            try:
                from tabpfn import TabPFNClassifier
                models["TabPFN"] = (lambda: TabPFNClassifier(device="cpu"))
            except Exception as e:  # noqa: BLE001
                print("[text] TabPFN unavailable:", repr(e)[:160], flush=True)
        for n in TRAIN_SIZES:
            for seed in SEEDS:
                ii = pool.index.get_indexer(_sub(pool, n, seed).index)
                for mname, mk in models.items():
                    try:
                        m = mk()
                        m.fit(Xp[ii], ypool[ii])
                        krows.append({"method": f"{kind}+{mname}", "n_train": n, "seed": seed, **metrics(yte, full_probs(m.predict_proba(Xt), m.classes_), C)})
                    except Exception as e:  # noqa: BLE001
                        krows.append({"method": f"{kind}+{mname}", "n_train": n, "seed": seed, "error": repr(e)[:160]})
        pd.DataFrame(krows).to_csv(os.path.join(OUT, f"pilot_text_metrics_{kind}.csv"), index=False)     # 每种特征单独落盘
        rows += krows
        print(f"[text] {kind} done", flush=True)
    for kind in EXT:                      # 本次未重算的特征沿用已落盘的逐特征结果
        if kind not in feats and os.path.exists(os.path.join(OUT, f"pilot_text_metrics_{kind}.csv")):
            rows += pd.read_csv(os.path.join(OUT, f"pilot_text_metrics_{kind}.csv")).to_dict("records")
    Pmaj = np.full((len(test), K), 1e-6)
    Pmaj[:, int(pd.Series(ypool).value_counts().idxmax())] = 1.0
    rows.append({"method": "majority(pool)", "n_train": 0, "seed": 0, **metrics(yte, Pmaj, C)})
    rows += rule_rows(test.state, yte, C)
    hindsight_audit(frame)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "pilot_text_metrics.csv"), index=False)
    pd.set_option("display.width", 220)
    ok = df[df.error.isna()] if "error" in df.columns else df
    print(ok.groupby(["method", "n_train"])[METRIC_COLS].agg(["mean", "std"]).round(4).to_string())
    if "error" in df.columns and df.error.notna().any():
        print("errors:", df[df.error.notna()][["method", "n_train"]].drop_duplicates().to_string(index=False))


# ------------------------------------------------------------------ evaluation of Tev1
def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _splits(y):
    for mk in (lambda: StratifiedKFold(3, shuffle=True, random_state=0), lambda: KFold(3, shuffle=True, random_state=0)):
        try:
            return list(mk().split(np.zeros(len(y)), y))
        except ValueError:
            continue
    return []


_HP_GRID = tuple((c, w) for c in (0.3, 3.0, 30.0) for w in (None, "balanced"))


def fit_lr(X, y, hp=None, grid=None):
    """逻辑回归；hp 为空时在训练子集内部用 3 折交叉验证按 NLL 选正则强度与类别加权（不接触测试集）。
    grid 可指定候选 (C, class_weight) 列表，例如只在纯文本模型选定超参数附近做小范围搜索。"""
    y = np.asarray(y)
    if hp is None:
        best, best_nll = (1.0, None), np.inf
        for cand in (grid or _HP_GRID):
            nll = []
            for tr, va in _splits(y):
                if len(np.unique(y[tr])) < 2:
                    continue
                m = LogisticRegression(C=cand[0], class_weight=cand[1], max_iter=3000).fit(X[tr], y[tr])
                P = full_probs(m.predict_proba(X[va]), m.classes_)
                nll.append(-np.log(np.clip(P[np.arange(len(va)), y[va]], 1e-9, None)).mean())
            if nll and np.mean(nll) < best_nll:
                best, best_nll = cand, float(np.mean(nll))
        hp = best
    return LogisticRegression(C=hp[0], class_weight=hp[1], max_iter=3000).fit(X, y)


class _FitLR:
    def get_params(self, deep=True):
        return {}

    def set_params(self, **kw):
        return self

    def fit(self, X, y):
        self.m_ = fit_lr(X, y)
        self.classes_ = self.m_.classes_
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(X)


def _fit_scale(logp, y, vector=False):
    """温度缩放（1 个参数）或向量缩放（温度 + 每类偏置），最小化训练子集 NLL。"""
    from scipy.optimize import minimize
    n = len(y)

    def unpack(th):
        return (float(np.exp(th[0])), np.clip(th[1:], -6.0, 6.0)) if vector else (float(np.exp(th[0])), np.zeros(K))

    def nll(th):
        T, b = unpack(th)
        return float(-np.log(np.clip(_softmax(logp / T + b)[np.arange(n), y], 1e-12, None)).mean())

    r = minimize(nll, np.zeros(1 + (K if vector else 0)), method="L-BFGS-B")
    return unpack(r.x)


def stack_probs(Xtr, ytr, oof_hp, P_text_te, lp_tr, lp_te):
    """对数线性堆叠 P ∝ P_text^w · P_tev1^((1-w)/T)。
    (w, T) 用训练子集内 3 折 OOF 的文本概率按 NLL 选定；OOF 文本模型沿用最终文本模型在训练子集内选定的超参数。"""
    oof = np.full((len(ytr), K), np.nan)
    for tr, va in _splits(ytr):
        if len(np.unique(ytr[tr])) < 2:
            continue
        m = fit_lr(Xtr[tr], ytr[tr], oof_hp)
        oof[va] = full_probs(m.predict_proba(Xtr[va]), m.classes_)
    ok = ~np.isnan(oof).any(1)
    best, best_nll = (1.0, 1.0), np.inf
    if ok.sum() >= 10:
        yy = ytr[ok]
        for w in np.arange(0.0, 1.001, 0.1):
            for T in (0.5, 1.0, 2.0, 4.0):
                v = float(-np.log(np.clip(_softmax(w * np.log(oof[ok]) + (1 - w) * lp_tr[ok] / T)[np.arange(len(yy)), yy], 1e-12, None)).mean())
                if v < best_nll:
                    best, best_nll = (float(w), T), v
    w, T = best
    return _softmax(w * np.log(P_text_te) + (1 - w) * lp_te / T), {"stack_w_text": w, "stack_T": T}


TEV1_ONLY = ("Tev1 + TempScale", "Tev1 + VectorScaling", "Tev1 probs + LR_cal", "Tev1 logit+concepts LR")
FUSIONS = {"concat scaled": "{k}+LR concat(Tev1 standardized)", "stacking": "{k}+LR stacking(Tev1)"}
# 评估里方法名统一写作 Tev1；导出结果时按 variant 换成实际模型名（Qwen 输出经 exp_iter11b_qwen.py export 转成 s1_q{mode}.jsonl）
MODEL_TAG = {"zs": "Tev1", "zs4b": "Tev1-4B", "qzsf": "Qwen-zsf", "qzsp": "Qwen-zsp", "qfsf": "Qwen-fsf"}


def _retag(d):
    for v, tag in MODEL_TAG.items():
        msk = d.variant == v
        d.loc[msk, "method"] = d.loc[msk, "method"].astype(str).str.replace("Tev1", tag, regex=False)
    return d


def run_eval(variants):
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    C = cost_matrix()
    Cn = C / C.max()
    pool, test = frame[frame.split == "pool"].reset_index(drop=True), frame[frame.split == "test"].reset_index(drop=True)
    pool_pos = {s: i for i, s in enumerate(pool.sample_id)}
    test_pos = {s: i for i, s in enumerate(test.sample_id)}
    feats = {}
    for kind in ("tfidf", "minilm"):
        try:
            feats[kind] = _load_text_features(kind)
        except Exception:  # noqa: BLE001
            pass
    rows, tests, complete, store = [], [], True, {}
    for variant in variants:
        if not os.path.exists(os.path.join(OUT, f"s1_{variant}.jsonl")):
            print(f"[eval] no checkpoint for {variant}")
            continue
        s1, P, Cc = load_s1(variant)
        pos = {s: i for i, s in enumerate(s1.sample_id)}
        tid = [s for s in test.sample_id if s in pos]
        pid = [s for s in pool.sample_id if s in pos]
        qi = np.array([pos[s] for s in tid])
        tj = np.array([test_pos[s] for s in tid])
        yte = s1.y.to_numpy(int)[qi]
        lat = s1.latency_s.to_numpy(float)[qi]
        ready = {(n, seed): set(_sub(pool, n, seed).sample_id) <= set(pid) for n in TRAIN_SIZES for seed in SEEDS}
        # 完整性以预注册的 Tev1 小试（测试集 + 训练池全量）为准；补全对照模型须测试集齐且 n<=100 的训练格全部就绪
        v_complete = len(tid) == len(test) and (
            len(pid) == len(pool) or (variant != "zs" and all(r for (n, _), r in ready.items())))
        complete = complete and v_complete
        # 完整性守卫：任一模型不完整，整份评估只写 *_partial 文件
        print(f"[eval|{variant}] test_done {len(tid)}/{len(test)} | pool_done {len(pid)}/{len(pool)} | "
              + ("COMPLETE" if complete else "PARTIAL（仅供中间参考，不作最终判定）"), flush=True)
        print(f"[eval|{variant}] P_S1 max-prob mean={P[qi].max(1).mean():.3f} | concept NaN rate={np.isnan(Cc[qi]).mean(0).round(3)} | "
              f"latency median={np.nanmedian(lat):.1f}s", flush=True)
        yh_b = np.argmin(P[qi] @ Cn, axis=1)
        for dname, yh in (("argmax", P[qi].argmax(1)), ("bayes", yh_b)):
            cm = pd.DataFrame([[int(((yte == a) & (yh == b)).sum()) for b in range(K)] for a in range(K)],
                              index=["true " + s for s in SHORT], columns=list(SHORT))
            print(f"[eval|{variant}] 混淆矩阵（{dname} 决策）：")
            print(cm.to_string())
        cost_b = Cn[yte, yh_b]
        threat_miss = sum(float(cost_b[(yte == a) & ~np.isin(yh_b, list(INTEGRITY))].sum()) for a in INTEGRITY)
        print(f"[eval|{variant}] 零样本 Bayes 决策总代价中，威胁类被判为非威胁类的占比：{threat_miss / max(float(cost_b.sum()), 1e-9):.3f}", flush=True)
        add = lambda m, Pq, ntr=0, sd=0, **kw: rows.append({"variant": variant, "method": m, "n_train": ntr, "seed": sd,  # noqa: E731
                                                            **metrics(yte, Pq, C), **kw})
        P_zs = P[qi]
        st = store[variant] = {"y": yte, "tid": tid, "P_zs": P_zs, "probs": {}}
        add("Tev1 zero-shot (n=0)", P_zs)
        rules = {}
        for r in rule_rows(test.state.to_numpy()[tj], yte, C):
            rows.append(dict(r, variant=variant))
            rules[r["method"]] = rule_probs(test.state.to_numpy()[tj], RULES[r["method"]])
        # 训练子集始终取自完整训练池的规范划法；某格的训练样本未全部推理完则整格跳过（不完整数据不另抽训练集）
        # 某格的训练样本未全部推理完则整格跳过（不完整数据不另抽训练集）
        print(f"[eval|{variant}] 可评估的训练格：{sum(ready.values())}/{len(ready)}", flush=True)
        if not any(ready.values()):
            continue
        lp = np.log(np.clip(P, 1e-6, None))
        lp_te = lp[qi]
        Xs1 = np.hstack([lp, np.nan_to_num(Cc, nan=0.5)])
        probs = st["probs"]
        for n in TRAIN_SIZES:
            for seed in SEEDS:
                if not ready[(n, seed)]:
                    continue
                tr = list(_sub(pool, n, seed).sample_id)
                ti = np.array([pos[s] for s in tr])
                ii = np.array([pool_pos[s] for s in tr])
                yi = s1.y.to_numpy(int)[ti]
                lp_tr = lp[ti]
                pr = probs.setdefault((n, seed), {})
                for name, vec in (("Tev1 + TempScale", False), ("Tev1 + VectorScaling", True)):
                    T_, b_ = _fit_scale(lp_tr, yi, vector=vec)
                    pr[name] = _softmax(lp_te / T_ + b_)
                    add(name, pr[name], n, seed, T=round(T_, 3))
                try:
                    h = gcr.GatedResidualHead(groups=("S0",)).fit(P[ti], yi)
                    use = h.oof_ is not None and not np.isnan(h.oof_).any()
                    pr["Tev1 probs + LR_cal"] = h.predict_proba(P[qi]) if use else P_zs
                    add("Tev1 probs + LR_cal", pr["Tev1 probs + LR_cal"], n, seed)
                except Exception as e:  # noqa: BLE001
                    rows.append({"variant": variant, "method": "Tev1 probs + LR_cal", "n_train": n, "seed": seed, "error": repr(e)[:160]})
                try:
                    lr1 = fit_lr(Xs1[ti], yi)
                    pr["Tev1 logit+concepts LR"] = full_probs(lr1.predict_proba(Xs1[qi]), lr1.classes_)
                    add("Tev1 logit+concepts LR", pr["Tev1 logit+concepts LR"], n, seed)
                except Exception as e:  # noqa: BLE001
                    rows.append({"variant": variant, "method": "Tev1 logit+concepts LR", "n_train": n, "seed": seed, "error": repr(e)[:160]})
                for kind, (Xp, Xt) in feats.items():
                    tname = f"{kind}+LR text"
                    try:
                        lr = fit_lr(Xp[ii], yi)
                        hp = (lr.C, lr.class_weight)
                        pr[tname] = full_probs(lr.predict_proba(Xt[tj]), lr.classes_)
                        add(tname, pr[tname], n, seed)
                    except Exception as e:  # noqa: BLE001
                        rows.append({"variant": variant, "method": tname, "n_train": n, "seed": seed, "error": repr(e)[:160]})
                        continue
                    # (a) 拼接：Tev1 块用训练子集的均值/标准差标准化，并在纯文本超参数附近小范围重新选参
                    mu, sd = Xs1[ti].mean(0), Xs1[ti].std(0) + 1e-6
                    cname = FUSIONS["concat scaled"].format(k=kind)
                    try:
                        lr2 = fit_lr(join(Xp[ii], (Xs1[ti] - mu) / sd), yi, grid=[(hp[0] * f, hp[1]) for f in (1.0, 0.1, 0.01)])
                        pr[cname] = full_probs(lr2.predict_proba(join(Xt[tj], (Xs1[qi] - mu) / sd)), lr2.classes_)
                        add(cname, pr[cname], n, seed, C=round(float(lr2.C), 4))
                    except Exception as e:  # noqa: BLE001
                        rows.append({"variant": variant, "method": cname, "n_train": n, "seed": seed, "error": repr(e)[:160]})
                    # (b) 2 参数对数线性堆叠
                    sname = FUSIONS["stacking"].format(k=kind)
                    try:
                        pr[sname], info = stack_probs(Xp[ii], yi, hp, pr[tname], lp_tr, lp_te)
                        add(sname, pr[sname], n, seed, **info)
                    except Exception as e:  # noqa: BLE001
                        rows.append({"variant": variant, "method": sname, "n_train": n, "seed": seed, "error": repr(e)[:160]})
            print(f"[eval|{variant}] n={n} done", flush=True)

        def paired_test(a, b, method, text_model, n, seed):
            if a is None or b is None:
                return
            bd = boot_diff(yte, a, b, C)
            tests.append({"variant": variant, "method": method, "text_model": text_model, "n_train": n, "seed": seed,
                          "cost_diff": bd["cost"][0], "cost_lo": bd["cost"][1], "cost_hi": bd["cost"][2],
                          "f1_diff": bd["macro_f1"][0], "f1_lo": bd["macro_f1"][1], "f1_hi": bd["macro_f1"][2]})

        for (n, seed), pr in probs.items():
            texts = {k: pr.get(f"{k}+LR text") for k in feats}
            ok_t = {k: v for k, v in texts.items() if v is not None}
            if not ok_t:
                continue
            best_k = min(ok_t, key=lambda k: float(Cn[yte, np.argmin(ok_t[k] @ Cn, axis=1)].mean()))
            for name in TEV1_ONLY:
                for k, v in ok_t.items():
                    paired_test(pr.get(name), v, name, k, n, seed)
                paired_test(pr.get(name), ok_t[best_k], name, "best_text", n, seed)
            for k, v in ok_t.items():
                for tpl in FUSIONS.values():
                    paired_test(pr.get(tpl.format(k=k)), v, tpl.format(k=k), k, n, seed)
                    paired_test(pr.get(tpl.format(k=k)), ok_t[best_k], tpl.format(k=k), "best_text", n, seed)
            if n == TRAIN_SIZES[0]:
                for k, v in ok_t.items():
                    paired_test(P_zs, v, "Tev1 zero-shot (n=0)", k, n, seed)
                paired_test(P_zs, rules.get("rule lexicon"), "Tev1 zero-shot (n=0)", "rule lexicon", 0, seed)
        print(f"[eval|{variant}] done", flush=True)

    # 跨模型配对检验：同一批测试样本上，模型 A 的各方法（含校准/融合）对 模型 B 的零样本（同一 Bayes 决策规则）
    cross = []
    for va, A in store.items():
        for vb, B in store.items():
            if va == vb or A["tid"] != B["tid"]:
                continue
            fusion_names = tuple(tpl.format(k=k) for k in feats for tpl in FUSIONS.values())
            for (n, seed), pr in A["probs"].items():
                for name in ("Tev1 zero-shot (n=0)",) + TEV1_ONLY + fusion_names:
                    Pa = A["P_zs"] if name.endswith("(n=0)") else pr.get(name)
                    if Pa is None:
                        continue
                    bd = boot_diff(A["y"], Pa, B["P_zs"], C)
                    cross.append({"variant": va, "vs_variant": vb, "method": name,
                                  "n_train": n, "seed": seed, "cost_diff": bd["cost"][0], "cost_lo": bd["cost"][1],
                                  "cost_hi": bd["cost"][2], "f1_diff": bd["macro_f1"][0], "f1_lo": bd["macro_f1"][1], "f1_hi": bd["macro_f1"][2]})
    sfx = "" if complete else "_partial"
    if cross:
        x = _retag(pd.DataFrame(cross))
        x["cost_sig_better"], x["cost_sig_worse"] = x.cost_hi < 0, x.cost_lo > 0
        x["f1_sig_better"], x["f1_sig_worse"] = x.f1_lo > 0, x.f1_hi < 0
        x.to_csv(os.path.join(OUT, f"pilot_tests_cross{sfx}.csv"), index=False)
        xs = x.groupby(["variant", "vs_variant", "method", "n_train"]).agg(
            n=("seed", "size"), cost_diff=("cost_diff", "mean"), cost_lo=("cost_lo", "mean"), cost_hi=("cost_hi", "mean"),
            cost_better=("cost_sig_better", "sum"), cost_worse=("cost_sig_worse", "sum"),
            f1_diff=("f1_diff", "mean"), f1_better=("f1_sig_better", "sum"), f1_worse=("f1_sig_worse", "sum")).reset_index()
        print()
        print("跨模型配对检验（diff = 前者 − 后者的零样本，负数 = 前者更好；代价已归一化到 [0,1]）：")
        print(xs.round(4).to_string(index=False))
    # 同口径配对检验：两个模型都有训练池预测时，逐格比较同一方法、同一训练子集下的校准/融合后概率
    cal = []
    order = list(store.items())
    for i, (va, A) in enumerate(order):
        for vb, B in order[i + 1:]:
            if A["tid"] != B["tid"]:
                continue
            for key, pa in A["probs"].items():
                pb = B["probs"].get(key) or {}
                for name, Pa in pa.items():
                    Pb = pb.get(name)
                    if Pb is None:
                        continue
                    bd = boot_diff(A["y"], Pa, Pb, C)
                    cal.append({"variant": va, "vs_variant": vb, "method": name,
                                "n_train": key[0], "seed": key[1], "cost_diff": bd["cost"][0], "cost_lo": bd["cost"][1],
                                "cost_hi": bd["cost"][2], "f1_diff": bd["macro_f1"][0], "f1_lo": bd["macro_f1"][1],
                                "f1_hi": bd["macro_f1"][2]})
    if cal:
        xc = _retag(pd.DataFrame(cal))
        xc["cost_sig_better"], xc["cost_sig_worse"] = xc.cost_hi < 0, xc.cost_lo > 0
        xc["f1_sig_better"], xc["f1_sig_worse"] = xc.f1_lo > 0, xc.f1_hi < 0
        xc.to_csv(os.path.join(OUT, f"pilot_tests_cross_cal{sfx}.csv"), index=False)
        xcs = xc.groupby(["variant", "vs_variant", "method", "n_train"]).agg(
            n=("seed", "size"), cost_diff=("cost_diff", "mean"), cost_lo=("cost_lo", "mean"), cost_hi=("cost_hi", "mean"),
            cost_better=("cost_sig_better", "sum"), cost_worse=("cost_sig_worse", "sum"),
            f1_diff=("f1_diff", "mean"), f1_better=("f1_sig_better", "sum"), f1_worse=("f1_sig_worse", "sum")).reset_index()
        print()
        print("同口径配对检验（两模型都经同一方法校准；diff = 前者 − 后者，负数 = 前者更好）：")
        print(xcs.round(4).to_string(index=False))
    df = _retag(pd.DataFrame(rows))
    df.to_csv(os.path.join(OUT, f"pilot_s1_metrics{sfx}.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 400)
    ok = df[df.error.isna()] if "error" in df.columns else df
    print(ok.groupby(["variant", "method", "n_train"])[METRIC_COLS].agg(["mean", "std"]).round(4).to_string())
    if "error" in df.columns and df.error.notna().any():
        print("errors:", df[df.error.notna()][["variant", "method", "n_train"]].drop_duplicates().to_string(index=False))
    if not tests:
        return
    t = _retag(pd.DataFrame(tests))
    t["cost_sig_better"], t["cost_sig_worse"] = t.cost_hi < 0, t.cost_lo > 0
    t["f1_sig_better"], t["f1_sig_worse"] = t.f1_lo > 0, t.f1_hi < 0      # F1 正数 = 前者更好
    t.to_csv(os.path.join(OUT, f"pilot_tests{sfx}.csv"), index=False)
    summ = t.groupby(["variant", "method", "text_model", "n_train"]).agg(
        n=("seed", "size"), cost_diff=("cost_diff", "mean"), cost_better=("cost_sig_better", "sum"), cost_worse=("cost_sig_worse", "sum"),
        f1_diff=("f1_diff", "mean"), f1_better=("f1_sig_better", "sum"), f1_worse=("f1_sig_worse", "sum")).reset_index()
    print()
    print("配对自助检验（diff = 前者 − 后者，负数 = 前者更好；代价已归一化到 [0,1]）：")
    print(summ.round(4).to_string(index=False))
    # 止损门：仅对预注册的 Tev1 小试（variant=zs），对最强文本基线（best_text），在 n<=100 的全部训练量上多数种子（>=2/3）代价显著更低
    gate_n = [x for x in TRAIN_SIZES if x <= 100]
    g = summ[(summ.text_model == "best_text") & summ.n_train.isin(gate_n) & (summ.variant == "zs")]
    verdict = []
    for method, gm in g.groupby("method"):
        cells = gm.set_index("n_train").reindex(gate_n)
        cell_pass = (cells.cost_better >= np.ceil(cells.n / 2)) & cells.cost_better.notna()
        verdict.append({"method": method, "cells_passed": int(cell_pass.fillna(False).sum()), "cells": len(gate_n),
                        "mean_cost_diff": float(cells.cost_diff.mean()), "gate_pass": bool(cell_pass.fillna(False).all())})
    v = pd.DataFrame(verdict).sort_values("mean_cost_diff")
    v.to_csv(os.path.join(OUT, f"pilot_gate{sfx}.csv"), index=False)
    print()
    print(f"止损门（对最强文本基线，n<=100 的 {len(gate_n)} 个训练量全部满足多数种子显著更低才算通过）：")
    print(v.round(4).to_string(index=False))
    print(f"共执行 {len(t)} 个配对检验；检验越多越容易出现偶然显著，结论以门判定表为准。" + ("" if complete else "【当前为不完整数据的中间结果】"))


def hindsight_breakdown(variant):
    """按“叙述前 300 词是否直接出现真实类别词干”分层，对比 Tev1 与文本基线（描述性统计，不做检验）。
    PHMSA 叙述含事后调查结论；此表用于说明 Tev1 的优势并非只来自照抄结论。"""
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    Cn = cost_matrix()
    Cn = Cn / Cn.max()
    pool, test = frame[frame.split == "pool"].reset_index(drop=True), frame[frame.split == "test"].reset_index(drop=True)
    pool_pos = {s: i for i, s in enumerate(pool.sample_id)}
    test_pos = {s: i for i, s in enumerate(test.sample_id)}
    s1, P, _ = load_s1(variant)
    pos = {s: i for i, s in enumerate(s1.sample_id)}
    tid = [s for s in test.sample_id if s in pos]
    qi = np.array([pos[s] for s in tid])
    tj = np.array([test_pos[s] for s in tid])
    y = s1.y.to_numpy(int)[qi]
    lp = np.log(np.clip(P, 1e-6, None))
    lex = RULES["rule classname"]
    hit = np.array([str(t).lower().count(lex[int(yy)][0]) > 0 for t, yy in zip(test.state.to_numpy()[tj], y)])
    feats = {}
    for kind in ("minilm", "tfidf"):
        try:
            feats[kind] = _load_text_features(kind)
        except Exception:  # noqa: BLE001
            pass
    cost = lambda Pr, msk: float(Cn[y[msk], np.argmin(Pr[msk] @ Cn, 1)].mean())   # noqa: E731
    acc = lambda Pr, msk: float((Pr[msk].argmax(1) == y[msk]).mean())              # noqa: E731
    cols = (("cost_text_names_true_class", cost, hit), ("cost_other", cost, ~hit),
            ("acc_argmax_text_names_true_class", acc, hit), ("acc_argmax_other", acc, ~hit))
    rows = []

    def add(method, n_train, text_model, L):
        rows.append({"method": method, "n_train": n_train, "text_model": text_model, "n_subsets": len(L),
                     **{col: float(np.mean([fn(a, msk) for a in L])) for col, fn, msk in cols}})

    add("Tev1 zero-shot", 0, "", [P[qi]])
    for n in TRAIN_SIZES:
        vs, tx = [], {k: [] for k in feats}
        for sd in SEEDS:
            tr = list(_sub(pool, n, sd).sample_id)
            if not set(tr) <= set(pos):
                continue
            ti = np.array([pos[s] for s in tr])
            ii = np.array([pool_pos[s] for s in tr])
            yi = s1.y.to_numpy(int)[ti]
            T_, b_ = _fit_scale(lp[ti], yi, vector=True)
            vs.append(_softmax(lp[qi] / T_ + b_))
            for k, (Xp, Xt) in feats.items():
                lr = fit_lr(Xp[ii], yi)
                tx[k].append(full_probs(lr.predict_proba(Xt[tj]), lr.classes_))
        if vs:
            add("Tev1 + VectorScaling", n, "", vs)
        for k, L in tx.items():
            if L:
                add(f"{k}+LR text", n, k, L)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "pilot_hindsight_subset.csv"), index=False)
    print(f"[hindsight] 测试集 {len(y)} 条：叙述直接出现真实类别词干 {int(hit.sum())} 条，未出现 {int((~hit).sum())} 条")
    pd.set_option("display.width", 220)
    print(d.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "s1", "text", "eval", "hindsight"])
    ap.add_argument("--variant", default="zs")
    ap.add_argument("--kinds", default="tfidf,minilm")
    a = ap.parse_args()
    {"prep": prep, "s1": lambda: run_s1(a.variant), "text": lambda: run_text([k for k in a.kinds.split(",") if k]),
     "eval": lambda: run_eval([v for v in a.variant.split(",") if v]),
     "hindsight": lambda: hindsight_breakdown(a.variant)}[a.cmd]()


if __name__ == "__main__":
    main()
