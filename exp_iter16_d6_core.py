# -*- coding: utf-8 -*-
"""D6（OSHA Severe Injury Reports · 能源行业子集，2015–2023，Event 代码前缀 8 类）正式实验 · 公共模块 + 文本基线。

标签与切分已冻结（runs/dataset_d6/d6_frame.csv：test 200 / pool 151，项目组 2026-12-09 批准），本模块只读、不改。
任务口径：事故叙述文本的自动定因 / 分诊（Automated Incident Coding & Triage），不是事发前预测。

与 D5（PHMSA）相同的部分：8 类、高危类 = {0,1,2}（漏判倍率 5、高危内互判 0.5、其余 1，汇报时除以最大值归一化）、
叙述前 300 词、嵌套子集抽样（p11._sub）、3 个种子、逻辑回归在训练子集内 3 折选超参。
与 D5 不同的部分（仅评估端）：
  * 词干表从 exp_iter15 的 EVENT_CODE 规则里剔除 5 个过宽 / 结果词（FIRE: flash；THERM: \\bgas / \\bskin / \\beye；CAUGHT: amputat），
    用于“去词干子集”（no_stem）与零训练规则基线；d6_frame.csv 的 stem_hit 列保持原样不动，本模块每次重新计算。
  * 训练规模 n ∈ {25, 50, 100, 151}（151 = 整个训练池）。
词干只用于评估端的子集划分与规则基线，不参与打标签，也不进入任何模型输入。

用法：
  python exp_iter16_d6_core.py            # 建 TF-IDF / MiniLM 特征（只在训练池上 fit）+ 文本基线
  python exp_iter16_d6_core.py --selfcheck
产出：runs/dataset_d6/feat_{tfidf,minilm}_{pool,test}.*、iter16_text_metrics.csv、iter16_text_probs.npz
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["PYTHONIOENCODING"] = "utf-8"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse import hstack, load_npz, save_npz  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg  # noqa: E402
import exp_iter11_phmsa_pilot as m  # noqa: E402  只复用 _sub / _splits / fit_lr / full_probs / _fit_scale，不触发任何推理
import exp_iter12_head_tail as i12  # noqa: E402
import exp_iter15_d6_build as b15  # noqa: E402

K = 8
assert m.K == i12.K == K == len(b15.EVENT_CODE["classes"])
CLASSES = list(b15.EVENT_CODE["classes"])
SHORT = list(b15.EVENT_CODE["short"])
THREAT = {0, 1, 2}
assert THREAT == set(b15.EVENT_CODE["threat"]) == set(m.INTEGRITY)
DIR = os.path.join(cfg.RUNS_DIR, "dataset_d6")
FRAME_PATH = os.path.join(DIR, "d6_frame.csv")
TRAIN_SIZES, SEEDS, KS = (25, 50, 100, 151), tuple(m.SEEDS), (1, 2, 3, 5, 10, 20)
N_TEST, N_POOL = 200, 151
EPS = 1e-6
THR = np.array([k in THREAT for k in range(K)])
LOWER = ("cost", "nll", "brier", "threat_miss_rate")
POINT = ("cost", "acc_bayes", "macro_f1_bayes", "threat_miss_rate", "acc_argmax", "nll", "brier")
# 评估端词干：从体检词表里剔除 5 个过宽 / 结果词（项目组 2026-12-09 指定）
DROP = {1: ("flash",), 2: (r"\bgas", r"\bskin", r"\beye"), 3: ("amputat",)}
RULES = [(c, desc, [p for p in pats if p not in DROP.get(c, ())]) for c, desc, pats in b15.EVENT_CODE["rules"]]
STEMS = {c: pats for c, _, pats in RULES}
assert sum(len(v) for v in STEMS.values()) == sum(len(p) for _, _, p in b15.EVENT_CODE["rules"]) - 5
MINILM_LOCAL = os.path.join(m.OUT, "minilm")


def log(msg):
    print(f"[iter16] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ------------------------------------------------------------------ task definition
def cmatrix(k_miss=5.0):
    return b15.cmatrix(K, THREAT, float(k_miss))


def cn(k_miss=5.0):
    C = cmatrix(k_miss)
    return C / C.max()


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_frame():
    """→ (test, pool)，行序与 d6_frame.csv 内各自出现顺序一致；并核对标签与切分未被改动。"""
    f = pd.read_csv(FRAME_PATH, dtype={"sample_id": str})
    assert f.sample_id.is_unique and len(f) == N_TEST + N_POOL
    code = b15.label_code(f.label_field.str.split().str[0], b15.EVENT_CODE["prefixes"], K - 1)
    assert (code == f.y.to_numpy(int)).all(), "y 与 Event 代码前缀不一致：d6_frame.csv 被改动"
    test, pool = f[f.split == "test"].reset_index(drop=True), f[f.split == "pool"].reset_index(drop=True)
    assert len(test) == N_TEST and len(pool) == N_POOL
    assert (test.year >= b15.T_EVENT).all() and (pool.year < b15.T_EVENT).all() and (f.year <= b15.YEAR_MAX_EVENT).all()
    assert set(test.sample_id) & set(pool.sample_id) == set()
    return test, pool


def stem_hits(states, y):
    """输入前 300 词里是否出现真实类别的（已剔除 5 词的）词干；OTHER 无词干，恒为 False。"""
    return b15.stem_hit(states, np.asarray(y, int), STEMS).astype(bool)


def rule_probs(states):
    """零训练规则基线：各类词干在叙述中的出现次数 → softmax。"""
    return b15.rule_probs(states, RULES, K)


# ------------------------------------------------------------------ metrics / bootstrap（与 exp_iter13 同一口径）
def flags(met, lo, hi):
    """→ (a 显著更好, a 显著更差)。diff = a − b：代价 / NLL / Brier / 威胁漏报率 负 = a 好；准确率 / 宏 F1 正 = a 好。"""
    return (hi < 0, lo > 0) if met in LOWER else (lo > 0, hi < 0)


def point_metrics(y, P, Cn):
    P = P / P.sum(1, keepdims=True)
    yh = np.argmin(P @ Cn, 1)
    Pc = np.clip(P, 1e-9, None)
    hit = THR[y]
    return {"cost": float(Cn[y, yh].mean()), "acc_bayes": float((yh == y).mean()),
            "macro_f1_bayes": float(i12._macro_f1_boot(y, yh)),
            "threat_miss_rate": float(((~THR[yh]) & hit).sum() / hit.sum()) if hit.any() else np.nan,
            "acc_argmax": float((P.argmax(1) == y).mean()),
            "nll": float(-np.log(Pc[np.arange(len(y)), y]).mean()),
            "brier": float(((P - np.eye(K)[y]) ** 2).sum(1).mean())}


def dec_metrics(y, yh, Cn):
    """决策级指标（路由 / 级联用）：输入已经是动作序列。"""
    hit = THR[y]
    return {"cost": float(Cn[y, yh].mean()), "acc_bayes": float((yh == y).mean()),
            "macro_f1_bayes": float(i12._macro_f1_boot(y, yh)),
            "threat_miss_rate": float(((~THR[yh]) & hit).sum() / hit.sum()) if hit.any() else np.nan}


def replicates(y, P, ya, Cn, idx):
    n = len(y)
    Pc, I = np.clip(P, 1e-9, None), np.eye(K)[y]
    cnt = np.maximum(THR[y].astype(float)[idx].sum(1), 1.0)
    return {"cost": Cn[y, ya][idx].mean(1),
            "acc_bayes": (ya == y).astype(float)[idx].mean(1),
            "nll": -np.log(Pc[np.arange(n), y])[idx].mean(1),
            "brier": ((Pc - I) ** 2).sum(1)[idx].mean(1),
            "macro_f1_bayes": i12._macro_f1_rows(y, ya, idx),
            "threat_miss_rate": ((~THR[ya]) & THR[y]).astype(float)[idx].sum(1) / cnt}


def _ci(v):
    return float(v.mean()), float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def boot_paired(y, Pa, Pb, Cn, boot, ya=None, yb=None):
    """a − b 的配对自助 95% 区间（同一组重采样下标）；键：cost / acc_bayes / nll / brier / macro_f1_bayes / threat_miss_rate。"""
    idx = np.random.default_rng(42).integers(0, len(y), (boot, len(y)))
    ya = np.argmin(Pa @ Cn, 1) if ya is None else ya
    yb = np.argmin(Pb @ Cn, 1) if yb is None else yb
    Ra, Rb = replicates(y, Pa, ya, Cn, idx), replicates(y, Pb, yb, Cn, idx)
    return {k: _ci(Ra[k] - Rb[k]) for k in Ra}


def reversal_table(t):
    """逐 (pair, subset, n_a, metric)：各 k 下的方向（各种子一致才算数）与胜负反转标记。"""
    if not len(t):
        return t
    g = t.groupby(["pair", "subset", "n_a", "metric", "k"]).agg(
        n_seeds=("seed", "nunique"), n_better=("sig_a_better", "sum"), n_worse=("sig_a_worse", "sum")).reset_index()
    g["status"] = np.where(g.n_better == g.n_seeds, "a_better", np.where(g.n_worse == g.n_seeds, "a_worse", "ns_or_mixed"))
    rows = []
    for (pair, sub, na, met), gg in g.groupby(["pair", "subset", "n_a", "metric"]):
        gg = gg.sort_values("k")
        st = gg.status.tolist()
        fb = next((int(k) for k, s in zip(gg.k, st) if s == "a_better"), None)
        fw = next((int(k) for k, s in zip(gg.k, st) if s == "a_worse"), None)
        rows.append({"pair": pair, "subset": sub, "n_a": na, "metric": met,
                     "status_by_k": " | ".join(f"k={int(k)}:{s}" for k, s in zip(gg.k, st)),
                     "status_k5": next((s for k, s in zip(gg.k, st) if k == 5), ""),
                     "first_k_a_better": fb, "first_k_a_worse": fw, "reversal": fb is not None and fw is not None})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ text features（只在训练池上 fit）
def fit_tfidf(pool):
    from sklearn.feature_extraction.text import TfidfVectorizer
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=50000, sublinear_tf=True)
    w.fit(pool.state)
    c.fit(pool.state)
    return w, c


def _tfidf_X(w, c, texts):
    return hstack([w.transform(texts), c.transform(texts)]).tocsr()


def _minilm_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MINILM_LOCAL)


def _embed(model, texts, batch_size=64):
    """与 D5 相同：150 词分段编码后取平均，覆盖全部输入。"""
    chunks, spans = [], []
    for t in texts:
        w = t.split()
        parts = [" ".join(w[i:i + 150]) for i in range(0, len(w), 150)] or [""]
        spans.append((len(chunks), len(chunks) + len(parts)))
        chunks += parts
    e = model.encode(chunks, batch_size=batch_size, show_progress_bar=False)
    return np.array([e[a:b].mean(0) for a, b in spans])


def build_features(test, pool, force=False):
    """→ {"tfidf": (Xp, Xt), "minilm": (Xp, Xt)}；已存在则直接读（force=True 重建）。"""
    out, t0 = {}, time.time()
    need = force or not (os.path.exists(os.path.join(DIR, "feat_tfidf_pool.npz")) and os.path.exists(os.path.join(DIR, "feat_minilm_pool.npy")))
    if need:
        w, c = fit_tfidf(pool)
        save_npz(os.path.join(DIR, "feat_tfidf_pool.npz"), _tfidf_X(w, c, pool.state))
        save_npz(os.path.join(DIR, "feat_tfidf_test.npz"), _tfidf_X(w, c, test.state))
        model = _minilm_model()
        np.save(os.path.join(DIR, "feat_minilm_pool.npy"), _embed(model, pool.state.tolist()))
        np.save(os.path.join(DIR, "feat_minilm_test.npy"), _embed(model, test.state.tolist()))
        log(f"特征已建立（{time.time() - t0:.0f} s）")
    out["tfidf"] = (load_npz(os.path.join(DIR, "feat_tfidf_pool.npz")), load_npz(os.path.join(DIR, "feat_tfidf_test.npz")))
    out["minilm"] = (np.load(os.path.join(DIR, "feat_minilm_pool.npy")), np.load(os.path.join(DIR, "feat_minilm_test.npy")))
    for kind, (Xp, Xt) in out.items():
        assert Xp.shape[0] == N_POOL and Xt.shape[0] == N_TEST, kind
    return out


# ------------------------------------------------------------------ text baselines
def run_text():
    test, pool = load_frame()
    C = cmatrix()
    yte, ypo = test.y.to_numpy(int), pool.y.to_numpy(int)
    feats = build_features(test, pool)
    rows, keys, Ps = [], [], []

    def add(method, n, seed, P):
        rows.append({"model": method, "n_train": n, "seed": seed, **i12.all_metrics(yte, P, C), "threat_miss_rate": point_metrics(yte, P, C)["threat_miss_rate"]})
        assert set(POINT) <= set(rows[-1]), "文本基线指标行缺列"
        keys.append((method, n, seed))
        Ps.append(P)

    add("rule lexicon", 0, 0, rule_probs(test.state))
    for kind in ("tfidf", "minilm"):
        Xp, Xt = feats[kind]
        for n in TRAIN_SIZES:
            for seed in SEEDS:
                ii = pool.index.get_indexer(m._sub(pool, n, seed).index)
                lr = m.fit_lr(Xp[ii], ypo[ii])
                add(f"{kind}+LR", n, seed, m.full_probs(lr.predict_proba(Xt), lr.classes_))
                log(f"{kind} n={n} seed={seed} k={len(ii)} hp=({lr.C}, {lr.class_weight}) cost={rows[-1]['cost']:.4f}")
    det = pd.DataFrame(rows)
    det.to_csv(os.path.join(DIR, "iter16_text_metrics.csv"), index=False)
    np.savez_compressed(os.path.join(DIR, "iter16_text_probs.npz"), method=np.array([k[0] for k in keys], dtype=str),
                        n_train=np.array([k[1] for k in keys], dtype=int), seed=np.array([k[2] for k in keys], dtype=int),
                        P=np.stack(Ps))
    return det


def load_text_probs():
    z = np.load(os.path.join(DIR, "iter16_text_probs.npz"))
    return {(str(a), int(b), int(c)): P for a, b, c, P in zip(z["method"], z["n_train"], z["seed"], z["P"])}


# ------------------------------------------------------------------ self-check
def selfcheck():
    rng = np.random.default_rng(0)
    C5 = cn(5)
    assert np.allclose(C5, np.array(json.load(open(os.path.join(DIR, "d6_meta.json"), encoding="utf-8"))["cost"]) / 5.0)
    assert cn(5)[0, 3] == 1.0 and cn(5)[0, 1] == 0.1 and cn(5)[3, 0] == 0.2 and cn(1)[0, 3] == 1.0 and cn(20)[0, 3] == 1.0
    assert np.allclose(cn(20)[0, 1], 0.5 / 20) and np.allclose(cn(20)[3, 0], 1 / 20) and np.allclose(cn(20)[3, 4], 1 / 20)
    old = {c: pats for c, _, pats in b15.EVENT_CODE["rules"]}
    for c, pats in STEMS.items():                                # 只少不多的 5 个词
        assert set(pats) <= set(old[c]) and len(old[c]) - len(pats) == len(DROP.get(c, ()))
    assert "flash" not in STEMS[1] and not any(x in STEMS[2] for x in (r"\bgas", r"\bskin", r"\beye")) and "amputat" not in STEMS[3]
    txt = ["An arc flash burned the worker", "gas exposure irritated the eye", "amputation of the finger", "An employee was struck by a pipe"]
    assert not stem_hits([txt[0]], [1])[0] and stem_hits([txt[3]], [4])[0] and not stem_hits([txt[3]], [7])[0]
    assert stem_hits(["an electric arc"], [0])[0]
    test, pool = load_frame()
    hit = stem_hits(test.state, test.y.to_numpy(int))
    assert (hit <= test.stem_hit.to_numpy(bool)).all(), "剔除词干后直出只应减少"
    log(f"测试集去词干：原直出 {int(test.stem_hit.sum())} → 现 {int(hit.sum())}；no_stem n={int((~hit).sum())}（其中 OTHER {int((~hit & (test.y == 7)).sum())}）")
    # 配对自助：a = b → 区间退化为 0；点估计与逐样本差一致
    y = rng.integers(0, K, 60)
    Pa, Pb = rng.dirichlet(np.ones(K), 60), rng.dirichlet(np.ones(K), 60)
    for v in boot_paired(y, Pa, Pa.copy(), C5, 200).values():
        assert max(abs(x) for x in v) < 1e-12
    d = boot_paired(y, Pa, Pb, C5, 400)
    ya, yb = np.argmin(Pa @ C5, 1), np.argmin(Pb @ C5, 1)
    assert abs(d["cost"][0] - (C5[y, ya] - C5[y, yb]).mean()) < 0.01     # 自助分布均值 ≈ 全样本点估计（蒙特卡洛误差内）
    assert d["cost"][1] <= d["cost"][2]
    assert flags("cost", -0.1, 0.1) == (False, False) and flags("cost", -0.2, -0.1) == (True, False) and flags("acc_bayes", 0.1, 0.2) == (True, False)
    # 子集抽样：嵌套（同 seed 下 n 越大包含越多）；n=151 = 整个训练池
    s25, s100 = set(m._sub(pool, 25, 42).sample_id), set(m._sub(pool, 100, 42).sample_id)
    assert s25 <= s100 and len(m._sub(pool, 151, 42)) == N_POOL
    # 规则基线与逻辑回归在合成特征上可跑
    assert np.allclose(rule_probs(test.state).sum(1), 1.0)
    X = rng.normal(size=(40, 5))
    yy = rng.integers(0, K, 40)
    lr = m.fit_lr(X, yy)
    assert lr.predict_proba(X).shape[1] == len(np.unique(yy))
    print("SELFCHECK_OK", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--force", action="store_true", help="重建特征文件")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if a.selfcheck:
        selfcheck()
    else:
        t0 = time.time()
        d = run_text()
        pd.set_option("display.width", 250)
        print(d.groupby(["model", "n_train"])[["cost", "acc_bayes", "macro_f1_bayes", "threat_miss_rate", "nll", "brier"]].mean().round(4).to_string())
        print(f"frame sha256 = {sha256(FRAME_PATH)} | {time.time() - t0:.0f} s")
    print("EXIT=0", flush=True)
