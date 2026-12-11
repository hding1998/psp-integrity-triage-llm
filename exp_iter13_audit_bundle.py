# -*- coding: utf-8 -*-
"""Stage B0（路线 B）：离线审计包。规格见 实验协议 Stage B0；全部基于已落盘概率，不新增任何推理。

B0.1 代价矩阵倍率敏感性：威胁漏报倍率 k ∈ {1, 2, 3, 5, 10, 20}（非威胁误判 = 1，威胁内互判 = 0.5，归一化除以 k）。
     覆盖 Tev1-4B / Qwen-4B-zsp / Qwen-4B-zslp（原生 logprobs）/ Tev1-0.8B 的零样本与校准头（取自 iter12_probs_*.npz）、TF-IDF+LR、MiniLM+LR、
     MiniLM 全参数微调（iter14a_minilm_ft_probs.npz）、Laya 零样本（若通过止损门）、关键词规则，以及 H1 级联（TF-IDF+LR n=100 → Tev1-4B，路由阈值与 bayes_min_risk 打分都按当前 k 重算）。
     输出 cost / macro_f1_bayes / acc_bayes / threat_miss_rate 的 3 种子均值±标准差与配对自助 95% 区间，并标出胜负反转。
B0.2 对称跨模型配对检验（Tev1-4B+M vs Qwen-zsp+M，同 n 同种子）、跨标注量检验、H1 → Tev1-4B+T2b 端到端（严格 OOT 阈值）。
B0.3 近期时间切片稳定性检查（Recent-Slice Temporal Stability Check）：测试集按事故年份切片（2022–2023 / 2024 / 2025–2026）。
     注意：Tev1 的训练截止期未知，Qwen3.5 的公开截止期也未在此核实，因此这只是近期切片稳定性检查，严禁表述为“反训练记忆验证”。
B0.4 全量合格 PHMSA 叙述上 test_year_from ∈ {2019, 2020, 2021, 2022} 的滚动按年 OOT 文本基线 + 零样本模型的分年份表现。

方向约定（全部统一）：diff = a − b；cost / nll / brier / threat_miss_rate 为负 = a 更好；acc / macro_f1 为正 = a 更好。
级联的概率类指标（nll / brier）按“被路由样本取慢模型概率、其余取快模型概率”的混合概率计算，决策类指标即级联的真实动作。
防泄露：文本基线沿用主评估的同一代码路径（p11.fit_lr，超参只在训练子集内 3 折选）；H1 阈值只在训练子集折外得分上选；
测试集只用于最终汇报。k=5 时文本基线与 H1 必须与冻结表逐值一致（容差 1e-6），否则直接退出。
既有断点与正式产物一律只读；输出统一为 runs/pilot_phmsa/iter13_*。

用法：
  python exp_iter13_audit_bundle.py b0            # B0.1 + B0.2 + B0.3
  python exp_iter13_audit_bundle.py b04           # B0.4（较慢，单独后台跑）
  python exp_iter13_audit_bundle.py b02 --qgen qzslp   # 仅对称跨模型配对，通用 LLM 一侧换成 Qwen 原生 logprobs → iter13_cross4b_tests_qzslp.csv
  python exp_iter13_audit_bundle.py selfcheck     # 纯合成数据自检，不做任何拟合
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exp_iter11_phmsa_pilot as m  # noqa: E402
import exp_iter12_head_tail as i12  # noqa: E402
import exp_iter12b_cascade_head as b12  # noqa: E402

K, OUT = m.K, m.OUT
KS = (1, 2, 3, 5, 10, 20)
SIZES_LLM, SIZES_TEXT = (25, 50, 100), (25, 50, 100, 200, 300)
BUDGETS = (0.3, 0.5)
THREAT = np.array([k in m.INTEGRITY for k in range(K)])
NPZ = {"zs4b": "", "qzsp": "", "zs": "_v2", "qzslp": "", "laya": ""}   # variant → iter12 概率文件后缀
FAM_NAME = {"zs4b": "Tev1-4B", "qzsp": "Qwen-4B zsp", "zs": "Tev1-0.8B", "qzsf": "Qwen-4B zsf", "qfsf": "Qwen-4B fsf",
            "qzslp": "Qwen-4B zslp", "tfidf": "TF-IDF+LR", "minilm": "MiniLM+LR", "rule": "rule lexicon", "laya": "Laya zs", "ft": "MiniLM-FT"}
FT_NPZ, FT_HEADS = os.path.join(OUT, "iter14a_minilm_ft_probs.npz"), {"ft": "minilm-ft", "ft+VS": "minilm-ft+VS(oof)"}   # B1.1 产出
QTAG = {"qzsp": "Qwen-zsp", "qzslp": "Qwen-zslp"}            # 配对检验表里的通用 LLM 一侧名称
POINT = ("cost", "acc_bayes", "macro_f1_bayes", "threat_miss_rate", "nll", "brier")
NOSTEM_METRICS = ("cost", "acc_bayes", "macro_f1_bayes", "brier", "nll")

FRAME = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
TEST = FRAME[FRAME.split == "test"].reset_index(drop=True)
POOL = FRAME[FRAME.split == "pool"].reset_index(drop=True)
YTE, YPOOL = TEST.y.to_numpy(int), POOL.y.to_numpy(int)
_LEX = m.RULES["rule classname"]
HIT = np.array([str(t).lower().count(_LEX[int(yy)][0]) > 0 for t, yy in zip(TEST.state, YTE)])   # 叙述前 300 词含真实类别词干
SUBSETS = {"all": np.ones(len(YTE), bool), "no_stem": ~HIT}
B, T_SLOW = None, None
FREEZE_WORST = {}                                   # 冻结核对的实际最大绝对偏差（容差 1e-6），写入 iter13_freeze_check.json 供披露引用


# ------------------------------------------------------------------ task definition
def cmatrix(k):
    """威胁漏报倍率 = k 的代价矩阵；k=5 时与主评估的 m.cost_matrix() 完全相同。"""
    C = np.ones((K, K))
    np.fill_diagonal(C, 0.0)
    for y in m.INTEGRITY:
        for p in m.INTEGRITY:
            if p != y:
                C[y, p] = 0.5
        for p in range(K):
            if p not in m.INTEGRITY:
                C[y, p] = float(k)
    return C


_CN = {}


def CN(k):
    if k not in _CN:
        _CN[k] = cmatrix(k) / cmatrix(k).max()
    return _CN[k]


def S(fam, head="", n=0):
    return (fam, head, n)


def lbl(spec):
    fam, head, n = spec
    name = FAM_NAME[fam] + ("" if head in ("", "zs") else f"+{head}")
    if fam == "laya" and head not in ("", "zs"):
        name = "Laya" + f"+{head}"
    return f"{name} (n={n})" if n else name


# ------------------------------------------------------------------ metrics / bootstrap
#   diff = a − b：cost / nll / brier / threat_miss_rate 为负 = a 更好；acc_bayes / macro_f1_bayes 为正 = a 更好
LOWER = ("cost", "nll", "brier", "threat_miss_rate")


def flags(met, lo, hi):
    """→ (a 显著更好, a 显著更差)。"""
    return (hi < 0, lo > 0) if met in LOWER else (lo > 0, hi < 0)


def point_metrics(y, P, Cn):
    P = P / P.sum(1, keepdims=True)
    yh = np.argmin(P @ Cn, 1)
    Pc = np.clip(P, 1e-9, None)
    hit = THREAT[y]
    return {"cost": float(Cn[y, yh].mean()), "acc_bayes": float((yh == y).mean()),
            "macro_f1_bayes": float(i12._macro_f1_boot(y, yh)),
            "threat_miss_rate": float(((~THREAT[yh]) & hit).sum() / hit.sum()) if hit.any() else np.nan,
            "acc_argmax": float((P.argmax(1) == y).mean()),
            "nll": float(-np.log(Pc[np.arange(len(y)), y]).mean()),
            "brier": float(((P - np.eye(K)[y]) ** 2).sum(1).mean())}


_IDX = {}


def _idx(n, boot):
    if (n, boot) not in _IDX:
        _IDX[(n, boot)] = np.random.default_rng(42).integers(0, n, (boot, n))
    return _IDX[(n, boot)]


def _ci(v):
    return float(v.mean()), float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def _replicates(y, P, ya, Cn, idx):
    """每次自助重采样的各项指标。"""
    n = len(y)
    Pc, I = np.clip(P, 1e-9, None), np.eye(K)[y]
    cnt = np.maximum(THREAT[y].astype(float)[idx].sum(1), 1.0)
    return {"cost": Cn[y, ya][idx].mean(1),
            "acc_bayes": (ya == y).astype(float)[idx].mean(1),
            "nll": -np.log(Pc[np.arange(n), y])[idx].mean(1),
            "brier": ((Pc - I) ** 2).sum(1)[idx].mean(1),
            "macro_f1_bayes": i12._macro_f1_rows(y, ya, idx),
            "threat_miss_rate": ((~THREAT[ya]) & THREAT[y]).astype(float)[idx].sum(1) / cnt}


def _diff(Ra, Rb):
    return {k: _ci(Ra[k] - Rb[k]) for k in Ra}


def boot_paired(y, Pa, Pb, Cn, boot, ya=None, yb=None):
    """a − b 的配对自助 95% 区间（同一组重采样下标）。"""
    idx = _idx(len(y), boot)
    ya = np.argmin(Pa @ Cn, 1) if ya is None else ya
    yb = np.argmin(Pb @ Cn, 1) if yb is None else yb
    return _diff(_replicates(y, Pa, ya, Cn, idx), _replicates(y, Pb, yb, Cn, idx))


def boot_unpaired(ya_, Pa, yb_, Pb, Cn, boot):
    """两组不相交样本（切片 vs 其余）的独立重采样区间。"""
    ra, rb = np.random.default_rng(42), np.random.default_rng(43)
    return _diff(_replicates(ya_, Pa, np.argmin(Pa @ Cn, 1), Cn, ra.integers(0, len(ya_), (boot, len(ya_)))),
                 _replicates(yb_, Pb, np.argmin(Pb @ Cn, 1), Cn, rb.integers(0, len(yb_), (boot, len(yb_)))))


# ------------------------------------------------------------------ probability sources（全部只读）
def _align(ids, P):
    pos = {s: i for i, s in enumerate(ids)}
    if not set(TEST.sample_id) <= set(pos):
        return None
    return P[[pos[s] for s in TEST.sample_id]]


def from_jsonl(variant):
    d, P, _ = m.load_s1(variant)
    return _align(d.sample_id, P)


def load_npz(variant, suffix):
    path = os.path.join(OUT, f"iter12_probs_{variant}{suffix}.npz")
    if not os.path.exists(path):
        print(f"[iter13] 缺少 {path}：{FAM_NAME.get(variant, variant)} 的校准头条目将全部跳过", flush=True)
        return None
    z = np.load(path)
    ids = z["sample_id"].astype(str)
    order = pd.Series(np.arange(len(ids)), index=ids)
    if not set(TEST.sample_id) <= set(ids):
        print(f"[iter13] {path}: 测试集样本 {len(ids)}/301 且未覆盖全部测试集 → 跳过", flush=True)
        return None
    order = order.loc[TEST.sample_id].to_numpy()
    assert (z["y"][order] == YTE).all(), f"{path} 的标签与 pilot_frame 不一致"
    out = {key: P for key, P in zip(zip(z["method"].astype(str), z["n_train"].astype(int), z["seed"].astype(int)), z["P"][:, order])}
    assert all(P.shape == (len(TEST), K) for P in out.values()), "iter12 概率文件的每组必须对齐为 (301, K)"   # 保存形状 (组数, 301, K)
    print(f"[iter13] 已载入 {path}：{len(out)} 组 (method, n, seed) × 301 条", flush=True)
    return out


CACHE_PATH = os.path.join(OUT, "iter13_cache_text_probs.npz")
_cache = None


def text_probs(kind, n, seed):
    """TF-IDF+LR / MiniLM+LR 的测试集概率：与主评估 run_text 完全相同的代码路径（p11.fit_lr 内部 3 折选超参）。"""
    global _cache
    if _cache is None:
        _cache = dict(np.load(CACHE_PATH)) if os.path.exists(CACHE_PATH) else {}
        print(f"[iter13] 文本基线缓存 {len(_cache)} 格（{os.path.basename(CACHE_PATH)}）", flush=True)
    key = f"{kind}__{n}__{seed}"     # n=300 时三个种子是同一批样本的不同行序，主评估未做种子折算，这里必须保持一致才能复现冻结表
    if key not in _cache:
        Xp, Xt = m._load_text_features(kind)
        ii = POOL.index.get_indexer(m._sub(POOL, n, seed).index)
        lr = m.fit_lr(Xp[ii], YPOOL[ii])
        _cache[key] = m.full_probs(lr.predict_proba(Xt), lr.classes_)
        np.savez_compressed(CACHE_PATH, **_cache)
        print(f"[iter13] 文本基线 {key} 拟合完成（hp={lr.C}, cw={lr.class_weight}）", flush=True)
    return _cache[key]


class Bundle:
    def __init__(self):
        self.npz = {v: load_npz(v, s) for v, s in NPZ.items()}
        self.npz["ft"] = None
        if os.path.exists(FT_NPZ):       # B1.1 全参数微调：method ∈ {minilm-ft, minilm-ft+VS(oof)}，键与 iter12 文件同构
            z = np.load(FT_NPZ)
            ids = z["sample_id"].astype(str)
            if set(TEST.sample_id) <= set(ids):
                order = pd.Series(np.arange(len(ids)), index=ids).loc[TEST.sample_id].to_numpy()
                assert (z["y"][order] == YTE).all(), f"{FT_NPZ} 的标签与 pilot_frame 不一致"
                self.npz["ft"] = {key: P for key, P in zip(zip(z["method"].astype(str), z["n_train"].astype(int), z["seed"].astype(int)), z["P"][:, order])}
                print(f"[iter13] 已载入 {FT_NPZ}：{len(self.npz['ft'])} 组 (method, n, seed) × 301 条", flush=True)
        else:
            print(f"[iter13] 缺少 {FT_NPZ}：MiniLM-FT 条目将全部跳过", flush=True)
        self.jsonl = {}
        for v in ("zs", "zs4b", "qzsp", "qzsf", "qfsf", "qzslp", "laya"):
            try:
                self.jsonl[v] = from_jsonl(v)
            except Exception as e:  # noqa: BLE001
                print(f"[iter13] {FAM_NAME[v]} 零样本不可用：{e!r}"[:200], flush=True)
                self.jsonl[v] = None
            if self.jsonl[v] is None:
                print(f"[iter13] {FAM_NAME[v]} 零样本测试集未满 301 条 → 相关条目跳过", flush=True)
        self.rule = m.rule_probs(TEST.state, m.RULES["rule lexicon"])

    def get(self, spec, seed=0):
        fam, head, n = spec
        if head == "zs" or n == 0:
            return self.rule if fam == "rule" else self.jsonl.get(fam)
        if fam in self.npz:
            if self.npz.get(fam) is None:
                return None
            key = (FT_HEADS[head], n, seed) if fam == "ft" and head in FT_HEADS else (head, n, seed)
            return self.npz[fam].get(key)
        if fam in ("tfidf", "minilm"):
            return text_probs(fam, n, seed)
        return None


def init_latency():
    """H1 绝对时间统一用 B2 纯净空闲基准（iter14d_clean_latency.csv 的 zs4b 中位延迟）；该表缺失时才退回推理记录中的延迟。"""
    global T_SLOW
    src = "推理记录"
    try:
        clean = pd.read_csv(os.path.join(OUT, "iter14d_clean_latency.csv"))
        row = clean[(clean.key == "zs4b") & (clean.n_calls > 0)]
        if len(row) and np.isfinite(float(row.latency_median_s.iloc[0])):
            T_SLOW, src = float(row.latency_median_s.iloc[0]), "B2 纯净空闲基准 iter14d_clean_latency.csv"
    except Exception as e:  # noqa: BLE001
        print(f"[iter13] 纯净延迟表不可用（{e!r}），退回推理记录延迟"[:200], flush=True)
    if T_SLOW is None:
        try:
            ids, _, lat, _, _ = b12.load_test(["zs4b"], True)
            T_SLOW = float(np.nanmedian(lat["zs4b"])) if len(ids) else None
        except Exception as e:  # noqa: BLE001
            print(f"[iter13] Tev1-4B 延迟不可用：{e!r}"[:200], flush=True)
            T_SLOW = None
    print(f"[iter13] t_slow(Tev1-4B 中位延迟) = {T_SLOW}（口径：{src}）", flush=True)


def frozen_checks():
    """k=5 时文本基线必须复现冻结表。"""
    bad, worst = 0, 0.0
    for kind, fn in (("tfidf", "pilot_text_metrics_tfidf.csv"), ("minilm", "pilot_text_metrics_minilm.csv")):
        old = pd.read_csv(os.path.join(OUT, fn))
        for _, r in old[old.method == f"{kind}+LR"].iterrows():
            got = point_metrics(YTE, text_probs(kind, int(r.n_train), int(r.seed)), CN(5))
            for a, b in (("cost", "cost"), ("acc_bayes", "acc_bayes"), ("macro_f1_bayes", "macro_f1_bayes"), ("nll", "nll"), ("brier", "brier")):
                worst = max(worst, abs(got[a] - r[b]))
                if abs(got[a] - r[b]) > 1e-6:
                    bad += 1
                    print(f"[iter13|冻结核对] 不一致 {kind} n={r.n_train} seed={r.seed} {a}: 现 {got[a]:.6f} vs 冻结 {r[b]:.6f}", flush=True)
    FREEZE_WORST["text_baselines_k5"] = worst
    if bad:
        raise SystemExit(f"[iter13] 文本基线与冻结表不一致 {bad} 处，终止（结果不可与既有表并列）")
    print(f"[iter13|冻结核对] k=5 文本基线（TF-IDF+LR、MiniLM+LR 全部 n×seed）与冻结表逐值一致（最大绝对偏差 {worst:.2e}，容差 1e-6）", flush=True)


# ------------------------------------------------------------------ H1（阈值与打分按 k 重算）
_H1 = {}


def h1_fast(n, seed):
    """TF-IDF+LR 快模型：与 iter12b.cascade 完全相同的超参选择 / 折外预测代码路径。"""
    if (n, seed) in _H1:
        return _H1[(n, seed)]
    Xp, Xt = m._load_text_features("tfidf")
    ii = POOL.index.get_indexer(m._sub(POOL, n, seed).index)
    ytr = YPOOL[ii]
    hp = b12.select_hp(Xp[ii], ytr)
    mdl = m.fit_lr(Xp[ii], ytr, hp)
    t0 = time.time()
    P_fast = m.full_probs(mdl.predict_proba(Xt), mdl.classes_)
    t_fast = (time.time() - t0) / Xt.shape[0]
    oof = np.full((len(ytr), K), np.nan)
    for tr, va in m._splits(ytr):
        if len(np.unique(ytr[tr])) < 2:
            continue
        fm = m.fit_lr(Xp[ii][tr], ytr[tr], hp)
        oof[va] = m.full_probs(fm.predict_proba(Xp[ii][va]), fm.classes_)
    ok = ~np.isnan(oof).any(1)
    _H1[(n, seed)] = {"P_fast": P_fast, "oof": oof[ok], "t_fast": t_fast, "hp": hp}
    return _H1[(n, seed)]


def h1_cells(k, slow, t_slow):
    """slow: {名称: (概率矩阵 或 seed → 概率矩阵 的函数, 慢模型所用标注量)}。→ 逐 (种子, 慢模型, 预算) 的级联结果。"""
    out = []
    for seed in m.SEEDS:
        fast = h1_fast(100, seed)
        for name, (ps, n_slow) in slow.items():
            P_slow = ps(seed) if callable(ps) else ps
            if P_slow is None:
                continue
            for b in BUDGETS:
                Cn = CN(k)
                s_oof, s_te = (fast["oof"] @ Cn).min(1), (fast["P_fast"] @ Cn).min(1)      # bayes_min_risk
                tau = float(np.quantile(s_oof, 1.0 - b))                                  # τ 只在训练子集折外得分上选
                rt = s_te >= tau
                ya, yb = np.argmin(fast["P_fast"] @ Cn, 1), np.argmin(P_slow @ Cn, 1)
                out.append({"slow": name, "k": k, "n_train": 100, "n_slow": n_slow, "seed": seed, "budget": b, "tau": tau,
                            "oof_route_rate": float((s_oof >= tau).mean()), "rt": rt, "ya": ya, "yb": yb,
                            "P_fast": fast["P_fast"], "P_slow": P_slow, "P_mix": np.where(rt[:, None], P_slow, fast["P_fast"]),
                            "t_fast": fast["t_fast"], "t_slow": t_slow})
    return out


def h1_table(cells, boot):
    rows, tests = [], []
    for c in cells:
        Cn = CN(c["k"])
        yh = np.argmin(c["P_mix"] @ Cn, 1)                                               # = 被路由处取慢模型动作
        rr = float(c["rt"].mean())
        avg = c["t_fast"] + rr * c["t_slow"] if c["t_slow"] else np.nan
        rec = {"slow": c["slow"], "k": c["k"], "n_train": c["n_train"], "seed": c["seed"], "budget": c["budget"],
               "tau": c["tau"], "oof_route_rate": c["oof_route_rate"], "n_routed": int(c["rt"].sum()), "route_rate": rr,
               "t_fast_s": c["t_fast"], "t_slow_s": c["t_slow"], "avg_latency_s": avg,
               "latency_reduction_pct": 100.0 * (1.0 - avg / c["t_slow"]) if c["t_slow"] else np.nan,
               "cost_all_fast": float(Cn[YTE, c["ya"]].mean()), "cost_all_slow": float(Cn[YTE, c["yb"]].mean()),
               **point_metrics(YTE, c["P_mix"], Cn)}
        for tag, ybase, Pbase in (("vs_all_fast", c["ya"], c["P_fast"]), ("vs_all_slow", c["yb"], c["P_slow"])):
            for met, (d, lo, hi) in boot_paired(YTE, c["P_mix"], Pbase, Cn, boot, ya=yh, yb=ybase).items():
                rec.update({f"{met}_{tag}_diff": d, f"{met}_{tag}_lo": lo, f"{met}_{tag}_hi": hi})
                tests.append({"pair": f"H1 TF-IDF(n=100)→{c['slow']} b={c['budget']:.0%} vs "
                                      + ("全快 TF-IDF+LR (n=100)" if tag == "vs_all_fast" else f"全慢 {c['slow']}"),
                              "a": f"H1→{c['slow']}", "b": "TF-IDF+LR (n=100)" if tag == "vs_all_fast" else c["slow"],
                              "n_a": 100, "n_b": 100 if tag == "vs_all_fast" else c["n_slow"], "seed": c["seed"], "k": c["k"],
                              "budget": c["budget"],
                              "subset": "all", "metric": met, "diff": d, "lo": lo, "hi": hi,
                              "sig_a_better": flags(met, lo, hi)[0], "sig_a_worse": flags(met, lo, hi)[1], "n": len(YTE)})
        rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(tests)


def h1_frozen_check(tab):
    """k=5、慢模型 = Tev1-4B 零样本的 H1 必须与 iter12b 冻结表逐值一致。"""
    old = pd.read_csv(os.path.join(OUT, "iter12b_h1_oot_zs4b.csv"))
    old = old[(old.fast == "Fast=TF-IDF+LR") & (old.scorer == "bayes_min_risk") & (old.n_train == 100)]
    new = tab[(tab.k == 5) & (tab.slow == "Tev1-4B zs")]
    bad, worst = 0, 0.0
    for _, r in old.iterrows():
        q = new[(new.seed == r.seed) & (new.budget == r.budget)]
        if not len(q):
            continue
        q = q.iloc[0]
        for a, b in (("cost", "cost"), ("route_rate", "route_rate"), ("n_routed", "n_routed"), ("threat_miss_rate", "threat_miss_rate"),
                     ("tau", "tau"), ("oof_route_rate", "oof_route_rate"), ("cost_all_fast", "cost_all_fast"), ("cost_all_slow", "cost_all_slow")):
            worst = max(worst, abs(float(q[a]) - float(r[b])))
            if abs(float(q[a]) - float(r[b])) > 1e-6:
                bad += 1
                print(f"[iter13|冻结核对] H1 不一致 seed={r.seed} b={r.budget} {a}: 现 {q[a]:.6f} vs 冻结 {r[b]:.6f}", flush=True)
    FREEZE_WORST["h1_k5"] = worst
    if bad or not len(new):
        raise SystemExit(f"[iter13] H1(k=5) 与冻结表不一致（{bad} 处，匹配行 {len(new)}），终止")
    print(f"[iter13|冻结核对] H1(k=5, TF-IDF+LR n=100 → Tev1-4B) 与 iter12b 冻结表逐值一致（最大绝对偏差 {worst:.2e}，容差 1e-6）", flush=True)
    json.dump(FREEZE_WORST, open(os.path.join(OUT, "iter13_freeze_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ------------------------------------------------------------------ generic paired tests
def run_pairs(pairs, ks, boot):
    rows, missing = [], set()
    for pr in pairs:
        for seed in pr["seeds"]:
            Pa, Pb = B.get(pr["a"], seed), B.get(pr["b"], seed)
            if Pa is None or Pb is None:
                missing.add(pr["pair"])
                continue
            for k in ks:
                for sub, msk in SUBSETS.items():
                    ma, mb = point_metrics(YTE[msk], Pa[msk], CN(k)), point_metrics(YTE[msk], Pb[msk], CN(k))
                    for met, (d, lo, hi) in boot_paired(YTE[msk], Pa[msk], Pb[msk], CN(k), boot).items():
                        rows.append({"pair": pr["pair"], "a": lbl(pr["a"]), "b": lbl(pr["b"]), "n_a": pr["a"][2], "n_b": pr["b"][2],
                                     "seed": seed, "k": k, "subset": sub, "metric": met, "diff": d, "lo": lo, "hi": hi,
                                     "sig_a_better": flags(met, lo, hi)[0], "sig_a_worse": flags(met, lo, hi)[1], "n": int(msk.sum()),
                                     **{f"a_{x}": ma[x] for x in POINT}, **{f"b_{x}": mb[x] for x in POINT}})
    for x in sorted(missing):
        print(f"[iter13] 跳过（概率缺失）{x}", flush=True)
    return pd.DataFrame(rows)


def agg_tests(df, by):
    if not len(df):
        return df
    df = df.copy()
    g = df.groupby(by)
    df["n_seeds"] = g["seed"].transform("nunique")
    df["n_better"] = g["sig_a_better"].transform("sum").astype(int)
    df["n_worse"] = g["sig_a_worse"].transform("sum").astype(int)
    return df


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


def std_pairs():
    T4, Q4, T8 = "zs4b", "qzsp", "zs"
    pairs = []

    def add(pair, a, b, seeds=None):
        pairs.append({"pair": pair, "a": a, "b": b, "seeds": seeds or (m.SEEDS if a[2] > 0 else (0,))})

    for h in ("VS_reg", "T2b", "T2b + T3"):
        for n in SIZES_LLM:
            add(f"Tev1-4B+{h} vs Qwen-zsp+{h} (n={n})", S(T4, h, n), S(Q4, h, n))
    add("Tev1-4B zs vs Qwen-zsp zs", S(T4, "zs"), S(Q4, "zs"))
    for n in SIZES_LLM:
        add(f"Tev1-4B+T2b vs MiniLM+LR (n={n})", S(T4, "T2b", n), S("minilm", n=n))
        add(f"Tev1-4B+T2b vs TF-IDF+LR (n={n})", S(T4, "T2b", n), S("tfidf", n=n))
        add(f"Tev1-0.8B+VS_reg vs MiniLM+LR (n={n})", S(T8, "VS_reg", n), S("minilm", n=n))
        add(f"Tev1-0.8B+VS_reg vs TF-IDF+LR (n={n})", S(T8, "VS_reg", n), S("tfidf", n=n))
        add(f"Tev1-4B+T2b vs Tev1-4B zs (n={n})", S(T4, "T2b", n), S(T4, "zs"))
        add(f"Tev1-4B+VS_reg vs Tev1-4B zs (n={n})", S(T4, "VS_reg", n), S(T4, "zs"))
        add(f"Tev1-4B+T2b vs Tev1-4B+VS_reg (n={n})", S(T4, "T2b", n), S(T4, "VS_reg", n))
    add("Tev1-4B zs vs MiniLM+LR n=300", S(T4, "zs"), S("minilm", n=300))
    add("Tev1-4B zs vs TF-IDF+LR n=300", S(T4, "zs"), S("tfidf", n=300))
    add("Tev1-0.8B+VS_reg n=25 vs MiniLM+LR n=300", S(T8, "VS_reg", 25), S("minilm", n=300), m.SEEDS)
    add("Tev1-0.8B+VS_reg n=25 vs TF-IDF+LR n=300", S(T8, "VS_reg", 25), S("tfidf", n=300), m.SEEDS)
    add("Tev1-0.8B zs vs rule lexicon", S(T8, "zs"), S("rule"))
    add("Tev1-4B zs vs Qwen-4B zsf (hard label)", S(T4, "zs"), S("qzsf"))
    add("Tev1-4B zs vs Qwen-4B fsf (hard label)", S(T4, "zs"), S("qfsf"))
    # ---- 2026-12-09 统一重跑新增：Qwen 原生 logprobs（zslp）、MiniLM 全参数微调、Laya ----
    for h in ("VS_reg", "T2b", "T2b + T3"):
        for n in SIZES_LLM:
            add(f"Tev1-4B+{h} vs Qwen-zslp+{h} (n={n})", S(T4, h, n), S("qzslp", h, n))
    add("Tev1-4B zs vs Qwen-zslp zs", S(T4, "zs"), S("qzslp", "zs"))
    add("Qwen-zslp zs vs Qwen-zsp zs", S("qzslp", "zs"), S(Q4, "zs"))
    for n in SIZES_LLM:
        add(f"MiniLM-FT+VS vs MiniLM-FT (n={n})", S("ft", "ft+VS", n), S("ft", "ft", n))
        add(f"MiniLM-FT+VS vs MiniLM+LR (n={n})", S("ft", "ft+VS", n), S("minilm", n=n))
        add(f"Tev1-4B+VS_reg vs MiniLM-FT+VS (n={n})", S(T4, "VS_reg", n), S("ft", "ft+VS", n))
    add("MiniLM-FT+VS vs MiniLM-FT (n=300)", S("ft", "ft+VS", 300), S("ft", "ft", 300), m.SEEDS[:1])
    add("MiniLM-FT+VS vs MiniLM+LR (n=300)", S("ft", "ft+VS", 300), S("minilm", n=300), m.SEEDS[:1])
    add("Tev1-4B zs vs MiniLM-FT+VS n=300", S(T4, "zs"), S("ft", "ft+VS", 300), (0,))
    add("Laya zs vs Tev1-0.8B zs", S("laya", "zs"), S(T8, "zs"))
    add("Laya zs vs Qwen-zslp zs", S("laya", "zs"), S("qzslp", "zs"))
    add("Tev1-4B zs vs Laya zs", S(T4, "zs"), S("laya", "zs"))
    return pairs


# ------------------------------------------------------------------ B0.1
def b01(boot, ks):
    t0 = time.time()
    frozen_checks()
    rows = []
    heads = {"zs4b": ("zs", "Tev1 + VectorScaling", "VS_reg", "T2a", "T2b", "T2b + T3", "VS_reg + T3"),
             "qzsp": ("zs", "VS_reg", "T2b", "T2b + T3"), "qzslp": ("zs", "VS_reg", "T2b", "T2b + T3"),
             "zs": ("zs", "Tev1 + VectorScaling", "VS_reg", "T2a", "T2b"), "qzsf": ("zs",), "qfsf": ("zs",),   # 后两项 = 硬标签对照
             "laya": ("zs", "VS_reg", "T2b"), "ft": ("ft", "ft+VS")}
    for fam, hl in heads.items():
        for head in hl:
            for n in ((0,) if head == "zs" else SIZES_TEXT):
                for seed in ((0,) if n == 0 else m.SEEDS):
                    P = B.get(S(fam, head, n), seed)
                    if P is None:
                        continue
                    for k in ks:
                        rows.append({"model": lbl(S(fam, head, n)), "family": fam, "head": head or "zs", "n_train": n,
                                     "seed": seed, "k": k, **point_metrics(YTE, P, CN(k))})
    for fam in ("tfidf", "minilm"):
        for n in SIZES_TEXT:
            for seed in (m.SEEDS[:1] if n >= len(POOL) else m.SEEDS):
                P = B.get(S(fam, n=n), seed)
                for k in ks:
                    rows.append({"model": lbl(S(fam, n=n)), "family": fam, "head": "", "n_train": n, "seed": seed, "k": k,
                                 **point_metrics(YTE, P, CN(k))})
    h1_tabs, h1_tests = [], []
    if B.jsonl.get("zs4b") is not None and T_SLOW:
        for k in ks:
            tab, t = h1_table(h1_cells(k, {"Tev1-4B zs": (B.jsonl["zs4b"], 0)}, T_SLOW), boot)
            h1_tabs.append(tab)
            h1_tests.append(t)
            for _, r in tab.iterrows():
                rows.append({"model": f"H1 TF-IDF(n=100)→Tev1-4B | b={r.budget:.0%}", "family": "h1", "head": "", "n_train": 100,
                             "seed": r.seed, "k": k, **{x: r[x] for x in POINT}, "route_rate": r.route_rate})
        h1_frozen_check(pd.concat(h1_tabs))
    else:
        print("[iter13] Tev1-4B 测试集未满 301 条或延迟缺失：H1 条目跳过", flush=True)
    for k in ks:
        rows.append({"model": "rule lexicon", "family": "rule", "head": "", "n_train": 0, "seed": 0, "k": k,
                     **point_metrics(YTE, B.rule, CN(k))})
    det = pd.DataFrame(rows)
    det.to_csv(os.path.join(OUT, "iter13_cost_sensitivity.csv"), index=False)
    cols = list(POINT) + ["route_rate"]
    summ = det.groupby(["model", "family", "head", "n_train", "k"])[cols].agg(["mean", "std"]).reset_index()
    summ.columns = ["_".join(x).rstrip("_") for x in summ.columns]
    summ = summ.merge(det.groupby(["model", "family", "head", "n_train", "k"]).size().rename("n_seeds").reset_index(),
                      on=["model", "family", "head", "n_train", "k"])
    summ.to_csv(os.path.join(OUT, "iter13_cost_sensitivity_summary.csv"), index=False)

    tests = [run_pairs(std_pairs(), ks, boot)] + h1_tests
    tests = agg_tests(pd.concat(tests, ignore_index=True), ["pair", "subset", "n_a", "metric", "k"])
    tests.to_csv(os.path.join(OUT, "iter13_cost_sensitivity_tests.csv"), index=False)
    rev = reversal_table(tests)
    rev.to_csv(os.path.join(OUT, "iter13_cost_reversals.csv"), index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    print(f"\n===== B0.1 倍率敏感性（{time.time() - t0:.0f} s）：归一化代价，各种子均值 =====")
    print(summ[summ.n_train.isin([0, 25, 100, 300])].pivot_table(index=["model", "n_train"], columns="k", values="cost_mean").round(4).to_string())
    print("\n===== 威胁漏报率，各种子均值 =====")
    print(summ[summ.n_train.isin([0, 25, 100, 300])].pivot_table(index=["model", "n_train"], columns="k", values="threat_miss_rate_mean").round(3).to_string())
    print("\n===== 宏 F1（Bayes 动作），各种子均值 =====")
    print(summ[summ.n_train.isin([0, 25, 100, 300])].pivot_table(index=["model", "n_train"], columns="k", values="macro_f1_bayes_mean").round(3).to_string())
    print("\n===== 配对检验（all 子集）：代价方向随 k 的变化；a_better = a 代价显著更低 =====")
    tc = tests[(tests.subset == "all") & (tests.metric == "cost")]
    print(tc.pivot_table(index=["pair"], columns="k", values="diff", aggfunc="mean").round(4).to_string())
    print("\n===== 出现胜负反转的 (pair, subset, n_a, metric) =====")
    print(rev[rev.reversal].drop(columns=["status_k5"]).to_string(index=False) if len(rev) else "无")
    print("B01_DONE", flush=True)


# ------------------------------------------------------------------ B0.2
def b02(boot, ks, qgen="qzsp"):
    """qgen = 'qzsp'（JSON 概率，默认，跑完整 B0.2）或 'qzslp'（Qwen 原生首 token logprobs；只跑第 (1) 块，输出带后缀的表）。"""
    t0 = time.time()
    T4, Q4, T8 = "zs4b", qgen, "zs"
    sfx = "" if qgen == "qzsp" else f"_{qgen}"
    # (1) 对称跨模型配对
    pairs = []
    for h in ("zs", "VS_reg", "T2b", "T2b + T3"):
        for n in ((0,) if h == "zs" else SIZES_LLM):
            pairs.append({"pair": f"Tev1-4B+{h} vs {QTAG[Q4]}+{h} (n={n})", "a": S(T4, h, n), "b": S(Q4, h, n),
                          "seeds": (0,) if h == "zs" else m.SEEDS})
    t1 = agg_tests(run_pairs(pairs, (5,), boot), ["pair", "subset", "metric"])

    def show_cross():
        for sub in ("all", "no_stem"):
            print(f"--- subset = {sub} ---")
            print(t1[t1.subset == sub].pivot_table(index=["pair", "metric"], values=["diff", "n_better", "n_worse"],
                                                    aggfunc={"diff": "mean", "n_better": "max", "n_worse": "max"}).round(4).to_string())

    if not len(t1):
        print(f"[iter13] 对称跨模型检验无可用的配对（{FAM_NAME[Q4]} 或 Tev1-4B 的校准头概率缺失）：不写 iter13_cross4b_tests{sfx}.csv", flush=True)
    else:
        t1.to_csv(os.path.join(OUT, f"iter13_cross4b_tests{sfx}.csv"), index=False)
    if sfx:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_rows", 400)
        print(f"\n===== B0.2（{time.time() - t0:.0f} s）对称跨模型：diff = Tev1-4B+M − {QTAG[Q4]}+M（代价/NLL/Brier 负 = Tev1 优；Acc/F1 正 = Tev1 优）=====")
        show_cross() if len(t1) else None
        print("B02_DONE", flush=True)
        return
    # (2) 跨标注量
    pairs = [{"pair": "Tev1-0.8B+VS_reg n=25 vs MiniLM+LR n=300", "a": S(T8, "VS_reg", 25), "b": S("minilm", n=300), "seeds": m.SEEDS},
             {"pair": "Tev1-0.8B+VS_reg n=25 vs TF-IDF+LR n=300", "a": S(T8, "VS_reg", 25), "b": S("tfidf", n=300), "seeds": m.SEEDS},
             {"pair": "Tev1-4B zs vs TF-IDF+LR n=300", "a": S(T4, "zs"), "b": S("tfidf", n=300), "seeds": (0,)},
             {"pair": "Tev1-4B zs vs MiniLM+LR n=300", "a": S(T4, "zs"), "b": S("minilm", n=300), "seeds": (0,)},
             {"pair": "Tev1-4B zs vs MiniLM-FT+VS n=300", "a": S(T4, "zs"), "b": S("ft", "ft+VS", 300), "seeds": (0,)},
             {"pair": "MiniLM-FT+VS n=25 vs MiniLM+LR n=300", "a": S("ft", "ft+VS", 25), "b": S("minilm", n=300), "seeds": m.SEEDS}]
    t2 = agg_tests(run_pairs(pairs, (5,), boot), ["pair", "subset", "metric"])
    t2.to_csv(os.path.join(OUT, "iter13_label_efficiency_tests.csv"), index=False)
    # (3) H1 → Tev1-4B+T2b 端到端（慢模型与快模型使用同一训练子集与种子；阈值仍只在训练子集折外得分上选）
    slow = {"Tev1-4B zs": (B.jsonl.get("zs4b"), 0)}
    if B.npz["zs4b"] is not None:
        slow["Tev1-4B+T2b"] = (lambda seed: B.npz["zs4b"].get(("T2b", 100, seed)), 100)
    if B.jsonl.get("zs4b") is None or not T_SLOW:
        print("[iter13] Tev1-4B 未就绪：H1+T2b 跳过", flush=True)
    else:
        cells = [c for c in h1_cells(5, slow, T_SLOW) if c["P_slow"] is not None]
        tab, t3 = h1_table(cells, boot)
        extra = []
        for seed in m.SEEDS:
            for b in BUDGETS:
                ca = next((c for c in cells if c["seed"] == seed and c["budget"] == b and c["slow"] == "Tev1-4B+T2b"), None)
                cb = next((c for c in cells if c["seed"] == seed and c["budget"] == b and c["slow"] == "Tev1-4B zs"), None)
                if ca is None or cb is None:
                    continue
                ya, yb = np.argmin(ca["P_mix"] @ CN(5), 1), np.argmin(cb["P_mix"] @ CN(5), 1)
                for met, (d, lo, hi) in boot_paired(YTE, ca["P_mix"], cb["P_mix"], CN(5), boot, ya=ya, yb=yb).items():
                    extra.append({"pair": "H1→Tev1-4B+T2b vs H1→Tev1-4B zs", "a": "H1→Tev1-4B+T2b", "b": "H1→Tev1-4B zs",
                                  "n_a": 100, "n_b": 100, "seed": seed, "k": 5, "budget": b, "subset": "all", "metric": met,
                                  "diff": d, "lo": lo, "hi": hi, "sig_a_better": flags(met, lo, hi)[0], "sig_a_worse": flags(met, lo, hi)[1], "n": len(YTE)})
        t3 = pd.concat([t3, pd.DataFrame(extra)], ignore_index=True)
        t3 = agg_tests(t3, ["pair", "budget", "metric"])
        tab.to_csv(os.path.join(OUT, "iter13_h1_plus_t2b.csv"), index=False)
        t3.to_csv(os.path.join(OUT, "iter13_h1_plus_t2b_tests.csv"), index=False)

    # (4) Laya 校准对照：同一校准头、同标注量下与 Tev1-4B / Qwen-zslp 对比，并对比自身零样本（概率缺失时自动跳过）
    pairs = []
    for h in ("VS_reg", "T2b"):
        for n in SIZES_LLM:
            pairs.append({"pair": f"Tev1-4B+{h} vs Laya+{h} (n={n})", "a": S(T4, h, n), "b": S("laya", h, n), "seeds": m.SEEDS})
            pairs.append({"pair": f"{QTAG['qzslp']}+{h} vs Laya+{h} (n={n})", "a": S("qzslp", h, n), "b": S("laya", h, n), "seeds": m.SEEDS})
            pairs.append({"pair": f"Laya+{h} vs Laya zs (n={n})", "a": S("laya", h, n), "b": S("laya", "zs"), "seeds": m.SEEDS})
    t4 = agg_tests(run_pairs(pairs, (5,), boot), ["pair", "subset", "metric"])
    t4.to_csv(os.path.join(OUT, "iter13_laya_cal_tests.csv"), index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    print(f"\n===== B0.2（{time.time() - t0:.0f} s）对称跨模型：diff = Tev1-4B+M − Qwen-zsp+M（代价/NLL/Brier 负 = Tev1 优；Acc/F1 正 = Tev1 优）=====")
    show_cross() if len(t1) else print("（无可用配对）")
    print("\n===== 跨标注量（all 子集）=====")
    print(t2[t2.subset == "all"][["pair", "metric", "diff", "lo", "hi", "n_better", "n_worse"]].round(4).to_string(index=False))
    print("\n===== Laya 校准对照（all 子集；diff = a − b，代价/NLL/Brier 负 = a 优；Acc/F1 正 = a 优）=====")
    print(t4[t4.subset == "all"][["pair", "metric", "diff", "lo", "hi", "n_better", "n_worse"]].round(4).to_string(index=False) if len(t4) else "（无可用配对）")
    print("B02_DONE", flush=True)


# ------------------------------------------------------------------ B0.3
def b03(boot, ks):
    t0 = time.time()
    yr = TEST.year.to_numpy(int)
    slices = {"2022-2023": yr <= 2023, "2024": yr == 2024, "2025-2026": yr >= 2025}
    models = [("Tev1-4B zs", S("zs4b", "zs")), ("Tev1-0.8B zs", S("zs", "zs")), ("Qwen-4B zsp", S("qzsp", "zs")),
              ("Qwen-4B zsf (hard label)", S("qzsf")), ("Qwen-4B fsf (hard label)", S("qfsf")),
              ("TF-IDF+LR (n=300)", S("tfidf", n=300)), ("MiniLM+LR (n=300)", S("minilm", n=300)),
              ("Qwen-4B zslp", S("qzslp", "zs")), ("Laya zs", S("laya", "zs"))]
    models = [(nm, B.get(sp)) for nm, sp in models]
    cross = [(i, j) for i in range(3) for j in (2, 3, 5, 6) if i != j] + [(0, 7)] + [(7, 1)] + [(8, i) for i in (0, 1, 5, 6)] + [(7, 8)]
    rows, tests = [], []
    for sname, msk in slices.items():
        for nm, P in models:
            if P is None:
                continue
            a, b = msk, ~msk
            rows.append({"slice": sname, "model": nm, "n": int(msk.sum()), "n_rest": int(b.sum()),
                         **point_metrics(YTE[a], P[a], CN(5)), **{f"rest_{x}": v for x, v in point_metrics(YTE[b], P[b], CN(5)).items()}})
            for met, (d, lo, hi) in boot_unpaired(YTE[a], P[a], YTE[b], P[b], CN(5), boot).items():
                tests.append({"slice": sname, "test": "slice vs rest", "model": nm, "metric": met, "diff": d, "lo": lo, "hi": hi,
                              "sig_pos": bool(lo > 0), "sig_neg": bool(hi < 0), "n": int(msk.sum())})   # 切片 vs 其余只是漂移描述，不分优劣
        for i, j in cross:
            na_, nb_, Pa, Pb = models[i][0], models[j][0], models[i][1], models[j][1]
            if Pa is None or Pb is None or na_ == nb_:
                continue
                for met, (d, lo, hi) in boot_paired(YTE[msk], Pa[msk], Pb[msk], CN(5), boot).items():
                    tests.append({"slice": sname, "test": f"{na_} vs {nb_}", "model": na_, "metric": met, "diff": d, "lo": lo, "hi": hi,
                                  "sig_a_better": flags(met, lo, hi)[0], "sig_a_worse": flags(met, lo, hi)[1], "n": int(msk.sum())})
    aud, tt = pd.DataFrame(rows), pd.DataFrame(tests)
    aud.to_csv(os.path.join(OUT, "iter13_year_slice_audit.csv"), index=False)
    tt.to_csv(os.path.join(OUT, "iter13_year_slice_tests.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    print(f"\n===== B0.3（{time.time() - t0:.0f} s）近期时间切片稳定性检查（Recent-Slice Temporal Stability Check）：归一化代价（括号内为其余年份）=====")
    print(aud.pivot_table(index="model", columns="slice", values="cost").round(4).to_string())
    print("\n--- 切片 vs 其余年份：代价差（负 = 该年份代价更低）---")
    print(tt[(tt.test == "slice vs rest") & (tt.metric == "cost")].pivot_table(index="model", columns="slice", values="diff").round(4).to_string())
    print("\n--- 各切片内配对：代价差（a − b，负 = a 优）---")
    x = tt[(tt.test != "slice vs rest") & (tt.metric == "cost")].copy()
    print(x.pivot_table(index="test", columns="slice", values="diff").round(4).to_string())
    print("注意：以上是近期时间切片稳定性检查；Tev1 与 Qwen 的官方训练截止日期均未独立核实，严禁表述为“反训练记忆验证”。", flush=True)
    print("B03_DONE", flush=True)


# ------------------------------------------------------------------ B0.4
def _strat(df, n):
    return df.groupby("y", group_keys=False).apply(lambda g: g.sample(max(1, round(n * len(g) / len(df))), random_state=m.cfg.GLOBAL_SEED))


def _minilm_all(texts):
    path = os.path.join(OUT, "iter13_cache_minilm_all.npy")
    if os.path.exists(path):
        e = np.load(path)
        if len(e) == len(texts):
            return e
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(os.path.join(OUT, "minilm"))
    chunks, spans = [], []
    for t in texts:                                     # 与主评估相同的分段编码口径
        w = t.split()
        parts = [" ".join(w[i:i + 150]) for i in range(0, len(w), 150)] or [""]
        spans.append((len(chunks), len(chunks) + len(parts)))
        chunks += parts
    e = enc.encode(chunks, batch_size=64, show_progress_bar=False)
    emb = np.array([e[a:b].mean(0) for a, b in spans])
    np.save(path, emb)
    return emb


def b04_zero_shot_by_year():
    """已推理的零样本模型按事故年份切片的表现（load_s1 的表不带 year 列，年份按 sample_id 回查 pilot_frame）。"""
    yr = FRAME.set_index("sample_id").year
    zs = []
    for v, name in (("zs", "Tev1-0.8B zs"), ("zs4b", "Tev1-4B zs"), ("qzsp", "Qwen-4B zsp"), ("qzsf", "Qwen-4B zsf (hard label)")):
        try:
            dd, P, _ = m.load_s1(v)
            years = dd.sample_id.astype(str).map(yr).astype(int)
        except Exception as e:  # noqa: BLE001
            print(f"[iter13|b04] {name} 不可用：{e!r}"[:160], flush=True)
            continue
        for yy, g in dd.groupby(years.to_numpy("int")):
            ii = g.index.to_numpy()
            zs.append({"model": name, "year": int(yy), "split": "test" if yy >= m.TEST_FROM else "pool", "n": len(g),
                       **point_metrics(g.y.to_numpy(int), P[ii], CN(5))})
    zdf = pd.DataFrame(zs)
    zdf.to_csv(os.path.join(OUT, "iter13_zero_shot_by_year.csv"), index=False)
    return zdf


def b04(boot, ks=None):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    t0 = time.time()
    raw = m._load_raw()
    d = raw[raw["NARRATIVE"].fillna("").str.split().str.len() >= 20].copy()
    d = d[d["CAUSE"].isin(m.CLASSES)]
    d["year"] = d["IYEAR"].astype(int)
    d["y"] = d["CAUSE"].map({c: i for i, c in enumerate(m.CLASSES)})
    d["state"] = d["NARRATIVE"].map(m._state)
    d["sample_id"] = "PHMSA-" + d["IYEAR"] + "-" + d["REPORT_NUMBER"].str.strip()
    d = d.reset_index(drop=True)
    print(f"[iter13|b04] 合格叙述 {len(d)} 条；分年份 {d.year.value_counts().sort_index().to_dict()}", flush=True)
    emb = _minilm_all(d.state.tolist())
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=50000, sublinear_tf=True)
    rows, dist = [], []
    for T in (2019, 2020, 2021, 2022):
        tr_all, te_all = d[d.year < T], d[d.year >= T]
        nte, npo = min(m.N_TEST, len(te_all)), min(m.N_POOL, len(tr_all))
        test, pool = _strat(te_all, nte), _strat(tr_all, npo)
        if T == m.TEST_FROM:
            print(f"[iter13|b04] 自检：T=2022 的测试采样与主评估测试集一致 = {set(test.sample_id) == set(TEST.sample_id)}", flush=True)
        for name, g in (("train_all", tr_all), ("test_all", te_all), ("train_sampled", pool), ("test_sampled", test)):
            vc = g.y.value_counts(normalize=True)
            dist.append({"test_year_from": T, "slice": name, "n": len(g), "year_min": int(g.year.min()), "year_max": int(g.year.max()),
                         **{f"share_{m.SHORT[k]}": float(vc.get(k, 0.0)) for k in range(K)}})
        feats = {"tfidf": (hstack([w.fit_transform(pool.state), c.fit_transform(pool.state)]).tocsr(),
                          hstack([w.transform(test.state), c.transform(test.state)]).tocsr()),
                 "minilm": (emb[pool.index.to_numpy()], emb[test.index.to_numpy()])}
        yte, ypo = test.y.to_numpy(int), pool.y.to_numpy(int)
        sizes = [n for n in m.TRAIN_SIZES if n <= len(pool)] + ([len(pool)] if len(pool) < max(m.TRAIN_SIZES) else [])
        for kind, (Xp, Xt) in feats.items():
            for n in sizes:
                for seed in (m.SEEDS if n < len(pool) else m.SEEDS[:1]):
                    tg = time.time()
                    ii = pool.index.get_indexer(m._sub(pool, n, seed).index)
                    lr = m.fit_lr(Xp[ii], ypo[ii])
                    P = m.full_probs(lr.predict_proba(Xt), lr.classes_)
                    rows.append({"test_year_from": T, "train_years": f"{int(d.year.min())}-{T - 1}", "test_years": f"{T}-{int(d.year.max())}",
                                 "feature": kind, "n_train": int(len(ii)), "n_pool": len(pool), "n_test": len(test), "seed": seed,
                                 "hp_C": lr.C, "hp_cw": lr.class_weight, **point_metrics(yte, P, CN(5))})
                    print(f"[iter13|b04] T={T} {kind} n={len(ii)} seed={seed} cost={rows[-1]['cost']:.4f} f1={rows[-1]['macro_f1_bayes']:.3f} ({time.time() - tg:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "iter13_rolling_oot.csv"), index=False)
    pd.DataFrame(dist).to_csv(os.path.join(OUT, "iter13_rolling_oot_classdist.csv"), index=False)
    # 零样本模型的分年份表现（已推理样本，样本量如实列出）
    b04_zero_shot_by_year()
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"\n===== B0.4（{time.time() - t0:.0f} s）滚动按年 OOT：文本基线归一化代价（各种子均值）=====")
    print(r.pivot_table(index=["feature", "n_train"], columns="test_year_from", values="cost", aggfunc="mean").round(4).to_string())
    print("\n--- 宏 F1（Bayes 动作）---")
    print(r.pivot_table(index=["feature", "n_train"], columns="test_year_from", values="macro_f1_bayes", aggfunc="mean").round(3).to_string())
    print("\n--- 类别占比（测试集全体，年份 ≥ T）---")
    print(pd.DataFrame(dist)[lambda x: x.slice == "test_all"].set_index("test_year_from")[[f"share_{s}" for s in m.SHORT] + ["n"]].round(3).to_string())
    print("B04_DONE", flush=True)


# ------------------------------------------------------------------ self-check（纯合成数据）
def selfcheck():
    assert np.array_equal(cmatrix(5), m.cost_matrix()), "k=5 的代价矩阵必须与主评估完全一致"
    for k in KS:
        assert cmatrix(k).max() == float(k) and CN(k)[0, 3] == 1.0 and CN(k)[0, 1] == 0.5 / k
    rng = np.random.default_rng(0)
    n = 40
    y = rng.integers(0, K, n)
    Pa, Pb = rng.dirichlet(np.ones(K) * 0.5, n), rng.dirichlet(np.ones(K) * 2.0, n)
    Cn = CN(5)
    idx = rng.integers(0, n, (25, n))
    Ra, ya = _replicates(y, Pa, np.argmin(Pa @ Cn, 1), Cn, idx), np.argmin(Pa @ Cn, 1)
    worst = 0.0
    for i in range(25):
        s = idx[i]
        mt = m.metrics(y[s], Pa[s], cmatrix(5))
        thr = THREAT[y[s]]
        worst = max(worst, max(abs(Ra[a][i] - mt[b]) for a, b in (("cost", "cost"), ("acc_bayes", "acc_bayes"), ("macro_f1_bayes", "macro_f1_bayes"),
                                                                   ("nll", "nll"), ("brier", "brier"))),
                    abs(Ra["threat_miss_rate"][i] - ((~THREAT[ya[s]]) & thr).sum() / thr.sum()))
    assert worst < 1e-9, worst
    good, uni = np.eye(K)[y] * 0.98 + 0.01, np.eye(K)[np.full(n, 7)] * 0.98 + 0.01     # 对照：一律判为非威胁类 OTH
    res = boot_paired(y, good, uni, Cn, 200)
    assert all(flags(k_, lo, hi) == (True, False) for k_, (d, lo, hi) in res.items()), "a 明显更好时：代价类上界 < 0，准确率类下界 > 0"
    res = boot_paired(y, uni, good, Cn, 200)
    assert all(flags(k_, lo, hi) == (False, True) for k_, (d, lo, hi) in res.items()), "a 明显更差时：代价类下界 > 0，准确率类上界 < 0"
    res = boot_paired(y, good, uni, Cn, 200, ya=y, yb=np.full(n, 7))            # 决策级
    assert res["cost"][2] < 0 and res["acc_bayes"][1] > 0
    res = boot_unpaired(y, good, y, uni, Cn, 200)                                        # 同一批样本、两侧独立重采样
    assert res["cost"][2] < 0 and abs(res["acc_bayes"][0] - boot_paired(y, good, uni, Cn, 200)["acc_bayes"][0]) < 0.02, \
        "独立重采样的点估计应与配对自助接近（区间会更宽，属正常）"
    # H1 路由：阈值只在折外得分上选；混合概率的 Bayes 动作 = 被路由处取慢模型动作
    fast = {"oof": Pb[:60], "P_fast": Pb[60:]}
    for b in BUDGETS:
        s_oof, s_te = (fast["oof"] @ Cn).min(1), (fast["P_fast"] @ Cn).min(1)
        tau = float(np.quantile(s_oof, 1.0 - b))
        rt = s_te >= tau
        mix = np.where(rt[:, None], Pa[60:], fast["P_fast"])
        assert np.array_equal(np.argmin(mix @ Cn, 1), np.where(rt, np.argmin(Pa[60:] @ Cn, 1), np.argmin(fast["P_fast"] @ Cn, 1)))
    print(f"[selfcheck] k=5 代价矩阵与主评估一致；自助重采样 vs 逐次调用 m.metrics 最大差 = {worst:.2e}")
    print("[selfcheck] 方向约定（代价/NLL/Brier/威胁漏报率负 = a 更好；准确率/宏 F1 正 = a 更好）、决策级与独立重采样、级联混合概率 = 级联真实动作：全部通过")
    print("[selfcheck] 说明：H1 / 文本基线对冻结表的逐值核对在 b01 运行时执行（需要真实概率，自检不做任何拟合）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("b0", "b01", "b02", "b03", "b04", "selfcheck"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--ks", default=",".join(map(str, KS)))
    ap.add_argument("--qgen", default="qzsp", choices=("qzsp", "qzslp"), help="仅 b02：通用 LLM 一侧用 JSON 概率还是原生首 token logprobs")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if a.cmd == "selfcheck":
        selfcheck()
        print("EXIT=0")
    else:
        B = Bundle()
        init_latency()
        ks = tuple(int(x) for x in a.ks.split(","))
        failed = []
        for name in {"b0": ("b01", "b02", "b03")}.get(a.cmd, (a.cmd,)):
            try:
                if name == "b02":
                    b02(a.boot, ks, "qzsp")
                    if a.cmd == "b0":        # 统一重跑：Qwen 原生 logprobs 的对称检验一并刷新（仍写带 _qzslp 后缀的独立表）
                        b02(a.boot, ks, "qzslp")
                else:
                    globals()[name](a.boot, ks)
            except SystemExit:
                raise
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                failed.append(name)
        print(f"B0_{a.cmd.upper()}_DONE failed={failed}", flush=True)
        if failed:
            sys.exit(1)
        print("EXIT=0")
