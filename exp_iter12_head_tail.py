# -*- coding: utf-8 -*-
"""路径 2 小试 · 头/尾轻量模块消融（迭代实验 12）：T1（概念门控 + 样本自适应温度）、T2（双路交叉门控）、
T3（代价聚焦校准损失）及其组合。规格见 实验协议 第四节。

数据：只读已落盘的 s1_{variant}.jsonl（默认 zs = Tev1-0.8B，601/601）、s1_qzsp.jsonl（仅作参照行）与 feat_tfidf_*；
     输出一律写 iter12_* 前缀，不改动任何既有断点或正式产物。单线程运行（脚本内强制 OMP/MKL/OPENBLAS=1）。

防泄露协议：
  * 训练子集 = p11._sub(pool, n, seed)（与主评估完全相同的嵌套划法），测试集从不参与任何选择；
  * 所有超参（正则 μ、门控正则、T3 的 β/λ）只在训练子集内部的 3 折交叉验证上按折外（OOF）预测选定；
  * 特征标准化的均值/标准差只在当前拟合集上计算（折内拟合时只看折内训练部分）；
  * 训练门控参数时，文本分支（TF-IDF+LR）概率必须用训练子集内部的 3 折 OOF 预测；为门控正则做交叉验证时，
    折内训练部分的文本概率再嵌套一层 3 折 OOF；只有预测测试集时才用全训练子集拟合的 TF-IDF+LR。

选择准则（均在折内 OOF 上）：
  T1 / T2 基础模块：OOF NLL 最小；VectorScaling（T1）或静态 Stacking（T2）作为并列候选参与选择，
                     新结构不占优时自动退回（detail 表 fallback 列如实记录）；
  T3 组合：OOF 归一化 Bayes 代价最小，且 OOF NLL 不得超过 λ=0 基线的 1.05 倍（校准度护栏）；
           没有满足护栏且代价更低的候选时退回 λ=0 基线。

用法：
  python exp_iter12_head_tail.py [--variant zs] [--sizes 25,50,100,200,300] [--boot 2000] [--selfcheck] [--extras] [--suffix _v2]
产出：runs/pilot_phmsa/iter12_{summary,detail,tests,hindsight,oof_vs_test}_{variant}{suffix}.csv

裁决后的默认运行列表（T1b 自适应温度已淘汰，不再运行）：
  VS_reg、VS_reg + T3、T1a、T2a、T2b、T2b + T3。
  VS_reg = VectorScaling + 与 T1 相同网格（MU_T1）的偏置 L2 正则；T1a 的折外退回基线由 VectorScaling 改为 VS_reg，
  从而把“偏置 L2 正则的增益”与“概念项 / 代价损失的增益”分开；VS_reg + T3 也在 MU_T1 网格上选 μ。
  --extras 另跑 T1a nonneg、T1a + T3、T2a + T3、无正则 VectorScaling + T3。
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exp_iter11_phmsa_pilot as m  # noqa: E402

K = m.K
OUT = m.OUT
EPS = 1e-6
# 先验稀疏结构：概念 j 只作用于对应类别；integrity_urgency 作用于威胁组 {EXC, CORR, MAT}
M_PRIOR = np.zeros((5, K))
for _j in range(4):
    M_PRIOR[_j, _j] = 1.0
M_PRIOR[4, :3] = 1.0
MU_T1 = (0.01, 0.05, 0.2, 1.0)
MU_GATE = (0.1, 0.5, 2.0, 10.0)
BETAS, LAMBDAS = (10.0, 25.0), (0.0, 0.5, 1.5, 4.0)
NLL_GUARD = 1.05
METRICS = ("cost", "acc_bayes", "macro_f1_bayes", "acc_argmax", "macro_f1_argmax", "bal_acc", "nll", "brier", "ece")
CLIP_TAU = (-2.0, 2.5)
VS, STK, TEXT, QWEN, ZS = ("Tev1 + VectorScaling", "tfidf+LR stacking(Tev1)", "tfidf+LR text",
                            "Qwen-zsp zero-shot (n=0)", "Tev1 zero-shot (n=0)")
VSREG = "VS_reg"                      # VectorScaling + 与 T1 相同网格的偏置 L2 正则（干净的正则消融对照）


# ------------------------------------------------------------------ metrics / tests
def ece(y, P, bins=10):
    conf, correct = P.max(1), (P.argmax(1) == y).astype(float)
    b = np.clip(np.digitize(conf, np.linspace(0.0, 1.0, bins + 1)[1:-1]), 0, bins - 1)
    return float(sum(abs(correct[b == k].mean() - conf[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def all_metrics(y, P, C):
    return {**m.metrics(y, P, C), "ece": ece(y, P)}


def _macro_f1_boot(y, yh):
    """与 m.metrics 的宏 F1 完全同一口径（分母为 0 时该类记 0）。"""
    tp = np.bincount(y[yh == y], minlength=K).astype(float)
    fp = np.bincount(yh, minlength=K) - tp
    fn = np.bincount(y, minlength=K) - tp
    return float((2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean())


def _macro_f1_rows(y, yh, idx):
    """_macro_f1_boot 的向量化版本：一次算出全部自助重采样行的宏 F1（口径完全相同）。idx 形状 (B, n)。"""
    yy, pp = y[idx].ravel(), yh[idx].ravel()
    b = np.repeat(np.arange(idx.shape[0]), idx.shape[1])
    tp = np.bincount(b * K + yy, weights=(yy == pp).astype(float), minlength=idx.shape[0] * K).reshape(-1, K)
    pred = np.bincount(b * K + pp, minlength=idx.shape[0] * K).reshape(-1, K).astype(float)
    true = np.bincount(b * K + yy, minlength=idx.shape[0] * K).reshape(-1, K).astype(float)
    fp, fn = pred - tp, true - tp
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean(1)


def paired_boot(y, Pa, Pb, Cn, boot, seed=42):
    """a − b 的配对自助 95% 区间（代价/NLL/Brier 负数 = a 更好；宏 F1 正数 = a 更好）。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, (boot, n))
    ya, yb = np.argmin(Pa @ Cn, 1), np.argmin(Pb @ Cn, 1)
    Pa, Pb = np.clip(Pa, 1e-9, None), np.clip(Pb, 1e-9, None)
    per = {"cost": Cn[y, ya] - Cn[y, yb],
           "nll": np.log(Pb[np.arange(n), y]) - np.log(Pa[np.arange(n), y]),
           "brier": ((Pa - np.eye(K)[y]) ** 2).sum(1) - ((Pb - np.eye(K)[y]) ** 2).sum(1)}
    out = {k: (float(v.mean()), float(np.quantile(v[idx].mean(1), 0.025)), float(np.quantile(v[idx].mean(1), 0.975)))
           for k, v in per.items()}
    f = _macro_f1_rows(y, ya, idx) - _macro_f1_rows(y, yb, idx)
    out["macro_f1"] = (float(f.mean()), float(np.quantile(f, 0.025)), float(np.quantile(f, 0.975)))
    return out


# ------------------------------------------------------------------ unified linear head
#   z(x) = w_main(x)·log p_main(x) + w_lex(x)·log p_lex(x) + b + Σ_j γ_j (c_j − 0.5) M[j,:]
#   T1 族：w_main = 1/τ，τ = exp(a0)（T1a）或 exp(clip(a0 + aH·H̃_std + aD·D_std, −2, 2.5))（T1b），w_lex = 0
#   T2 族：w_main = (1 − g)/exp(a0)，w_lex = g = σ(vᵀu(x))，u 的标准化统计只在拟合集上算
def _spec(concepts=False, adapt=False, gate=False, bias=False, c4=True):
    return {"concepts": concepts, "adapt": adapt, "gate": gate, "bias": bias, "c4": c4}


def _n_params(sp):
    return 1 + (2 if sp["adapt"] else 0) + (K if sp["bias"] else 0) + (5 if sp["concepts"] else 0) + (_u_dim(sp) if sp["gate"] else 0)


def _u_dim(sp):
    return 5 if sp.get("c4", True) else 4


def _slices(sp):
    i, sl = 1, {}
    if sp["adapt"]:
        i = 3
    if sp["bias"]:
        sl["b"], i = slice(i, i + K), i + K
    if sp["concepts"]:
        sl["g"], i = slice(i, i + 5), i + 5
    if sp["gate"]:
        sl["v"] = slice(i, i + _u_dim(sp))
    return sl


def _prep(view, sp):
    p, lp, c = view["p"], view["lp"], view["c"]
    d = {"lp": lp, "phi": c - 0.5, "y": view["y"]}
    d["H"] = -(p * np.log(np.clip(p, 1e-12, None))).sum(1) / np.log(K)
    if sp["adapt"]:
        d["D"] = np.abs(p[:, list(m.INTEGRITY)].sum(1) - c[:, 4])
    if sp["gate"]:
        q = np.clip(view["plex"], EPS, None)
        q = q / q.sum(1, keepdims=True)
        pm = 0.5 * (p + q)

        def kl(a, b):
            return (a * (np.log(np.clip(a, 1e-12, None)) - np.log(np.clip(b, 1e-12, None)))).sum(1)

        cols = [np.ones(len(p)), -(q * np.log(np.clip(q, 1e-12, None))).sum(1) / np.log(K), d["H"],
                (0.5 * kl(p, pm) + 0.5 * kl(q, pm)) / np.log(2.0)]
        if sp.get("c4", True):
            cols.append(c[:, 4])
        d["u"] = np.column_stack(cols)
        d["llex"] = np.log(q)
    return d


def _consts(prep, sp):
    cs = {}
    if sp["adapt"]:
        cs["H_mu"], cs["H_sd"] = float(prep["H"].mean()), float(prep["H"].std() + 1e-6)
        cs["D_mu"], cs["D_sd"] = float(prep["D"].mean()), float(prep["D"].std() + 1e-6)
    if sp["gate"]:
        cs["u_mu"], cs["u_sd"] = prep["u"].mean(0), prep["u"].std(0) + 1e-6
        cs["u_mu"][0], cs["u_sd"][0] = 0.0, 1.0          # 常数列不标准化
    return cs


def _forward(th, sp, prep, cs):
    sl, t = _slices(sp), {"a0": th[0], "aH": th[1] if sp["adapt"] else 0.0, "aD": th[2] if sp["adapt"] else 0.0}
    for k in sl:
        t[k] = th[sl[k]]
    if sp["adapt"]:
        Hs, Ds = (prep["H"] - cs["H_mu"]) / cs["H_sd"], (prep["D"] - cs["D_mu"]) / cs["D_sd"]
        raw = t["a0"] + t["aH"] * Hs + t["aD"] * Ds
        inside = (raw > CLIP_TAU[0]) & (raw < CLIP_TAU[1])
        wm = np.exp(-np.clip(raw, *CLIP_TAU))
    else:
        Hs = Ds = inside = None
        wm = np.exp(-t["a0"])
    base = prep["lp"] * (wm[:, None] if sp["adapt"] else wm)
    rest = (prep["phi"] @ (t["g"][:, None] * M_PRIOR)) if sp["concepts"] else 0.0
    if sp["bias"]:
        rest = rest + t["b"]
    if sp["gate"]:
        g = expit(((prep["u"] - cs["u_mu"]) / cs["u_sd"]) @ t["v"])
        return (1.0 - g)[:, None] * base + g[:, None] * prep["llex"] + rest, base, g, wm, inside, Hs, Ds
    return base + rest, base, None, wm, inside, Hs, Ds


def _obj(th, sp, prep, cs, mu, lam, beta, Cn):
    z, base, g, wm, inside, Hs, Ds = _forward(th, sp, prep, cs)
    sl = _slices(sp)
    P = m._softmax(z)
    y, n = prep["y"], len(prep["y"])
    ar = np.arange(n)
    loss = float(-np.log(np.clip(P[ar, y], 1e-12, None)).mean())
    gz = P.copy()
    gz[ar, y] -= 1.0
    gz /= n
    if lam > 0:                                   # 代价聚焦项：Σ_a q_β(a|x)·C(y,a)
        q = m._softmax(-beta * (P @ Cn))
        cy = Cn[y]
        Lc = (q * cy).sum(1)
        loss += lam * float(Lc.mean())
        h = (-beta * q * (cy - Lc[:, None])) @ Cn.T
        gz += lam * P * (h - (P * h).sum(1, keepdims=True)) / n
    grad, reg = np.zeros_like(th), 0.0
    z_main = ((1.0 - g)[:, None] * base) if sp["gate"] else base
    if sp["gate"]:
        u = (prep["u"] - cs["u_mu"]) / cs["u_sd"]
        gv = u.T @ ((gz * (prep["llex"] - base)).sum(1) * (g * (1.0 - g)))   # 每个样本对 g 的梯度，再链式到 v
        grad[sl["v"]] = gv + 2.0 * mu * np.r_[0.0, th[sl["v"]][1:]]
        reg += float((th[sl["v"]][1:] ** 2).sum())
        if sp["bias"]:
            grad[sl["b"]] = gz.sum(0) + 2.0 * mu * th[sl["b"]]
            reg += float((th[sl["b"]] ** 2).sum())
    else:
        if sp["adapt"]:
            gs = (gz * z_main * inside[:, None]).sum(1)            # 每个样本对 log τ 的梯度
            grad[1] = 2.0 * mu * th[1] - (gs * Hs).sum()
            grad[2] = 2.0 * mu * th[2] - (gs * Ds).sum()
            reg += float(th[1] ** 2 + th[2] ** 2)
        if sp["bias"]:
            grad[sl["b"]] = gz.sum(0) + 2.0 * mu * th[sl["b"]]
            reg += float((th[sl["b"]] ** 2).sum())
        if sp["concepts"]:
            grad[sl["g"]] = ((gz @ M_PRIOR.T) * prep["phi"]).sum(0) + 2.0 * mu * th[sl["g"]]
            reg += float((th[sl["g"]] ** 2).sum())
    grad[0] = -(gz * z_main * (inside[:, None] if sp["adapt"] else 1.0)).sum()     # 裁剪区外 log τ 的梯度为 0
    return loss + mu * reg, grad


def fit_head(view, cfg):
    sp = cfg["spec"]
    prep = _prep(view, sp)
    cs = _consts(prep, sp)
    bounds = [(None, None)] * _n_params(sp)
    if cfg.get("nonneg") and sp["concepts"]:
        bounds[_slices(sp)["g"]] = [(0.0, None)] * 5
    r = minimize(_obj, np.zeros(_n_params(sp)), args=(sp, prep, cs, cfg["mu"], cfg["lam"], cfg["beta"], cfg["Cn"]),
                 jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    return {"theta": r.x, "cs": cs, "spec": sp, "converged": bool(r.success)}


def predict_head(params, view):
    z, _, g, *_ = _forward(params["theta"], params["spec"], _prep(view, params["spec"]), params["cs"])
    return m._softmax(z), g


def _param_summary(params):
    th, sp = params["theta"], params["spec"]
    sl = _slices(sp)
    d = {"temperature": float(np.exp(th[0])), "converged": params["converged"]}
    if sp["bias"]:
        d["norm_b"] = float(np.linalg.norm(th[sl["b"]]))
    if sp["concepts"]:
        d.update({f"gamma_{j}": float(v) for j, v in enumerate(th[sl["g"]])})
    if sp["adapt"]:
        d["alpha_H"], d["alpha_D"] = float(th[1]), float(th[2])
    if sp["gate"]:
        d.update({"gate_const": float(expit(th[sl["v"]][0]))})
        d.update({f"gate_w_{nm}": float(v) for nm, v in zip(("Hlex", "Htev", "JS", "c4"), th[sl["v"]][1:])})
    return d


def stack_from_oof(raw, lp_a, ya, P_text_te, lp_b):
    """与 m.stack_probs 的 (w, T) 折外选择及最终融合逐行等价，但复用已算好的折外文本概率 raw（未填补均匀分布，含 NaN 行）。"""
    ok = ~np.isnan(raw).any(1)
    best, best_nll = (1.0, 1.0), np.inf
    if ok.sum() >= 10:
        yy = ya[ok]
        for w in np.arange(0.0, 1.001, 0.1):
            for T in (0.5, 1.0, 2.0, 4.0):
                v = float(-np.log(np.clip(m._softmax(w * np.log(raw[ok]) + (1 - w) * lp_a[ok] / T)[np.arange(len(yy)), yy], 1e-12, None)).mean())
                if v < best_nll:
                    best, best_nll = (float(w), T), v
    w, T = best
    return m._softmax(w * np.log(P_text_te) + (1 - w) * lp_b / T)


def selfcheck():
    rng = np.random.default_rng(0)
    Cn = m.cost_matrix() / 5.0
    worst = 0.0
    for sp in (_spec(concepts=True, bias=True), _spec(concepts=True, adapt=True, bias=True), _spec(gate=True),
               _spec(gate=True, bias=True), _spec(bias=True), _spec(gate=True, bias=True, c4=False), _spec(bias=True, adapt=True)):
        for lam, mu in ((0.0, 0.2), (1.5, 0.05)):
            n = 17
            v = {"p": m._softmax(rng.normal(size=(n, K))), "y": rng.integers(0, K, n), "c": rng.random((n, 5)),
                 "plex": m._softmax(rng.normal(size=(n, K)))}
            v["lp"] = np.log(np.clip(v["p"], EPS, None))
            prep = _prep(v, sp)
            cs = _consts(prep, sp)
            th = rng.normal(scale=0.3, size=_n_params(sp))
            _, g = _obj(th, sp, prep, cs, mu, lam, 10.0, Cn)
            num = np.array([(_obj(th + e, sp, prep, cs, mu, lam, 10.0, Cn)[0]
                             - _obj(th - e, sp, prep, cs, mu, lam, 10.0, Cn)[0]) / 2e-6 for e in np.eye(len(th)) * 1e-6])
            worst = max(worst, float(np.abs(g - num).max() / max(np.abs(num).max(), 1e-9)))
    print(f"[selfcheck] 解析梯度 vs 数值梯度 最大相对误差 = {worst:.2e}", flush=True)
    if worst > 1e-5:
        raise SystemExit("[selfcheck] 梯度不一致，终止")
    # 自适应温度整体落入裁剪区（log τ = 3 > 2.5）时，log τ 及其两个系数的梯度必须为 0（纯正则项除外）
    n = 17
    v = {"p": m._softmax(rng.normal(size=(n, K))), "y": rng.integers(0, K, n), "c": rng.random((n, 5)),
         "plex": m._softmax(rng.normal(size=(n, K)))}
    v["lp"] = np.log(np.clip(v["p"], EPS, None))
    sp = _spec(concepts=True, adapt=True, bias=True)
    prep, cs = _prep(v, sp), _consts(_prep(v, sp), sp)
    th = rng.normal(scale=0.3, size=_n_params(sp))
    th[:3] = (3.0, 0.0, 0.0)
    g_clip = _obj(th, sp, prep, cs, 0.0, 0.0, 10.0, Cn)[1]
    assert abs(g_clip[0]) < 1e-12 and abs(g_clip[1]) < 1e-12 and abs(g_clip[2]) < 1e-12, "裁剪区外梯度不为 0"
    # 向量化宏 F1 与逐行循环版逐值一致
    y0 = rng.integers(0, K, 60)
    y0[:20], y0[20:40] = 0, 1                                     # 只出现部分类别，覆盖“缺类记 0”的情形
    ya0, yb0 = rng.integers(0, K, 60), rng.integers(0, K, 60)
    idx0 = np.random.default_rng(1).integers(0, 60, (300, 60))
    f_vec = _macro_f1_rows(y0, ya0, idx0) - _macro_f1_rows(y0, yb0, idx0)
    f_loop = np.array([_macro_f1_boot(y0[i], ya0[i]) - _macro_f1_boot(y0[i], yb0[i]) for i in idx0])
    print(f"[selfcheck] 向量化宏 F1 vs 循环版 最大差 = {np.abs(f_vec - f_loop).max():.2e}", flush=True)
    assert np.abs(f_vec - f_loop).max() < 1e-12
    # 复用折外文本概率的堆叠与既有 m.stack_probs 逐值一致
    X0 = rng.normal(size=(30, 6))
    oof0 = np.full((30, K), np.nan)
    for a0, b0 in m._splits(y0[:30]):                              # 与 m.stack_probs 相同：在这 30 条内部划分
        l0 = m.fit_lr(X0[a0], y0[a0], (1.0, None))
        oof0[b0] = m.full_probs(l0.predict_proba(X0[b0]), l0.classes_)
    pa, pb = m._softmax(rng.normal(size=(30, K))), m._softmax(rng.normal(size=(30, K)))
    lp_a, lp_b = np.log(np.clip(pa, EPS, None)), np.log(np.clip(pb, EPS, None))
    p_ref = m.stack_probs(X0, y0[:30], (1.0, None), pa, lp_a, lp_b)[0]
    p_new = stack_from_oof(oof0, lp_a, y0[:30], pa, lp_b)
    print(f"[selfcheck] 缓存折外概率的堆叠 vs m.stack_probs 最大概率差 = {np.abs(p_ref - p_new).max():.2e}", flush=True)
    assert np.abs(p_ref - p_new).max() < 1e-12
    v = {"p": m._softmax(rng.normal(size=(40, K))), "c": np.full((40, 5), 0.5)}
    v["y"], v["lp"] = rng.integers(0, K, 40), np.log(np.clip(v["p"], EPS, None))
    pr = predict_head(fit_head(v, {"spec": _spec(bias=True), "mu": 0.0, "lam": 0.0, "beta": 0.0, "Cn": Cn}), v)[0]
    T, b = m._fit_scale(v["lp"], v["y"], vector=True)
    gap = float(np.abs(pr - m._softmax(v["lp"] / T + b)).max())
    print(f"[selfcheck] 零正则偏置头 vs 既有 VectorScaling 的最大概率差 = {gap:.2e}", flush=True)
    if gap > 2e-3:
        raise SystemExit("[selfcheck] 与既有 VectorScaling 不一致，终止")


# ------------------------------------------------------------------ cross-validated selection
def _tag(cfg):
    parts = [f"mu={cfg['mu']:g}"]
    if cfg["beta"]:
        parts.append(f"beta={cfg['beta']:g}")
    if cfg["lam"]:
        parts.append(f"lam={cfg['lam']:g}")
    if cfg.get("nonneg"):
        parts.append("gamma>=0")
    return ",".join(parts)


def _oof_stats(P, y, Cn):
    return {"oof_nll": float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-9, None)).mean()),
            "oof_cost": float(Cn[y, np.argmin(P @ Cn, 1)].mean()), "oof_n": len(y)}


def _cv(grid, folds, Cn):
    res = []
    for cfg in grid:
        Pv, yv = [], []
        for fv, vv in folds:
            Pv.append(predict_head(fit_head(fv, dict(cfg, Cn=Cn)), vv)[0])
            yv.append(vv["y"])
        P, yy = np.vstack(Pv), np.concatenate(yv)
        res.append({**cfg, **_oof_stats(P, yy, Cn), "tag": _tag(cfg)})
    return res


def _pick_nll(res, extra):
    """按折外 NLL 选择；extra 为退回候选（既有的简单方法）。返回 (选中项, 是否退回)。"""
    best = min(res, key=lambda r: r["oof_nll"])
    for e in extra:
        if e["oof_nll"] < best["oof_nll"]:
            return e, True
    return best, False


def _pick_cost_guard(res, base):
    """T3：折外代价最小且 NLL 不超过基线 1.05 倍；并列取 NLL 低者；不占优则退回 λ=0 基线。"""
    ok = [r for r in res if r["oof_nll"] <= NLL_GUARD * base["oof_nll"]]
    if not ok:
        return base, True
    best = min(ok, key=lambda r: (round(r["oof_cost"], 12), r["oof_nll"]))
    return (best, False) if best["oof_cost"] < base["oof_cost"] - 1e-12 else (base, True)


# ------------------------------------------------------------------ main
def run(variant, sizes, boot, extras=False, suffix=""):
    t0 = time.time()
    C = m.cost_matrix()
    Cn = C / C.max()
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    pool = frame[frame.split == "pool"].reset_index(drop=True)
    test = frame[frame.split == "test"].reset_index(drop=True)
    assert len(test) == 301, "测试集应为 301 条"
    s1, P, Cc = m.load_s1(variant)
    pos = {s: i for i, s in enumerate(s1.sample_id)}
    has_c = not np.isnan(Cc).all()
    Cc = np.nan_to_num(Cc, nan=0.5)
    lp_all = np.log(np.clip(P, EPS, None))
    tid = [s for s in test.sample_id if s in pos]
    test_pos = {s: i for i, s in enumerate(test.sample_id)}
    qi, tj = np.array([pos[s] for s in tid]), np.array([test_pos[s] for s in tid])
    yte = s1.y.to_numpy(int)[qi]
    Xp, Xt = m._load_text_features("tfidf")
    vte = {"lp": lp_all[qi], "p": P[qi], "c": Cc[qi], "y": yte}
    lex = m.RULES["rule classname"]                        # 去词干子集：叙述前 300 词不含真实类别词干
    hit = np.array([str(t).lower().count(lex[int(yy)][0]) > 0 for t, yy in zip(test.state.to_numpy()[tj], yte)])
    print(f"[iter12] variant={variant} has_concepts={has_c} | test n={len(tid)} | 含词干 {int(hit.sum())} / 去词干 {int((~hit).sum())}", flush=True)

    P_q = None
    try:
        q, PQ, _ = m.load_s1("qzsp")
        PQ = pd.DataFrame(PQ, index=q.sample_id)
        if set(tid) <= set(PQ.index):
            P_q = PQ.loc[tid].to_numpy()
    except Exception:  # noqa: BLE001
        P_q = None

    sp_vs = _spec(bias=True)
    sp_t1a = _spec(concepts=True, bias=True)
    sp_t2a, sp_t2b = _spec(gate=True, c4=has_c), _spec(gate=True, bias=True, c4=has_c)

    def grid_mu(sp, mus):
        return [dict(spec=sp, mu=mu, lam=0.0, beta=0.0) for mu in mus]

    def grid_lam(sp, mus):
        return [dict(spec=sp, mu=mu, lam=lm, beta=bt) for mu in mus for bt in BETAS for lm in LAMBDAS[1:]]

    rows, probs, hindsight = [], {}, []

    def record(method, n, seed, P_te, oof, sel, npar, extra=None, kind="new"):
        mt = all_metrics(yte, P_te, C)
        rows.append({"variant": variant, "method": method, "n_train": n, "seed": seed, "kind": kind, "n_params": npar,
                     "oof_n": oof.get("oof_n"), "oof_nll": oof.get("oof_nll"), "oof_cost": oof.get("oof_cost"),
                     "selected": sel, **mt, **(extra or {})})
        probs[(method, n, seed)] = P_te
        hs = {"variant": variant, "method": method, "n_train": n, "seed": seed}
        for name, msk in (("no_stem", ~hit), ("stem", hit)):
            hs.update({f"{k}_{name}": v for k, v in all_metrics(yte[msk], P_te[msk], C).items()
                       if k in ("cost", "acc_bayes", "macro_f1_bayes", "acc_argmax", "nll", "brier")})
        hindsight.append(hs)

    record(ZS, 0, 0, vte["p"], {}, "none", 0, kind="baseline")
    if P_q is not None:
        record(QWEN, 0, 0, P_q, {}, "none", 0, kind="ref")

    for n in sizes:
        for seed in m.SEEDS:
            tr = list(m._sub(pool, n, seed).sample_id)
            if not set(tr) <= set(pos):
                print(f"[iter12] n={n} seed={seed}: 训练格未就绪，跳过", flush=True)
                continue
            tg = time.time()
            ti = np.array([pos[s] for s in tr])
            ii = pool.index.get_indexer(m._sub(pool, n, seed).index)
            yi = s1.y.to_numpy(int)[ti]
            vtr = {"lp": lp_all[ti], "p": P[ti], "c": Cc[ti], "y": yi}

            # ---- 既有基线：与主评估完全相同的代码路径（便于与冻结表逐值核对）
            Tt = m._fit_scale(vtr["lp"], yi)[0]
            record("Tev1 + TempScale", n, seed, m._softmax(vte["lp"] / Tt), {}, f"T={Tt:.3f}", 1, kind="baseline")
            T0, b0 = m._fit_scale(vtr["lp"], yi, vector=True)
            P_vs = m._softmax(vte["lp"] / T0 + b0)
            record(VS, n, seed, P_vs, {}, f"T={T0:.3f}", 1 + K, kind="baseline")
            lr = m.fit_lr(Xp[ii], yi)
            hp = (lr.C, lr.class_weight)
            P_text_te = m.full_probs(lr.predict_proba(Xt[tj]), lr.classes_)
            record(TEXT, n, seed, P_text_te, {}, f"C={float(hp[0]):g},cw={hp[1]}", 0, kind="baseline")
            P_stk, info = m.stack_probs(Xp[ii], yi, hp, P_text_te, vtr["lp"], vte["lp"])
            record(STK, n, seed, P_stk, {}, f"w={info['stack_w_text']:.1f},T={info['stack_T']:g}", 2, kind="baseline")

            def V(idx, **kw):
                return dict(lp=vtr["lp"][idx], p=vtr["p"][idx], c=vtr["c"][idx], y=yi[idx], **kw)

            folds = m._splits(yi)
            vfold = [(V(a), V(b)) for a, b in folds]
            # VectorScaling 的折外预测：T1 族的退回候选
            Pv = np.vstack([m._softmax(V(b)["lp"] / t + bb) for (a, b), (t, bb) in
                            zip(folds, [m._fit_scale(V(a)["lp"], yi[a], vector=True) for a, _ in folds])])
            yv = np.concatenate([yi[b] for _, b in folds])
            base_vs = dict(_oof_stats(Pv, yv, Cn), tag="VectorScaling")

            results = {}

            def emit(name, sp, res, base, P_base, v_fit, v_pred):
                sel, fb = _pick_nll(res, [base])
                if fb:
                    P_te, ex = P_base, {"fallback": base["tag"]}
                else:
                    par = fit_head(v_fit, dict(sel, Cn=Cn))
                    P_te, g_te = predict_head(par, v_pred)
                    ex = {"fallback": "", **_param_summary(par)}
                    if sp["gate"]:
                        ex["gate_test_mean"], ex["gate_test_sd"] = float(g_te.mean()), float(g_te.std())
                record(name, n, seed, P_te, sel, sel["tag"], _n_params(sp), ex)
                results[name] = (sel, P_te)

            # ---- VS_reg：与 T1 同一 L2 网格、但不含概念项。T1a 的退回基线改为它，从而把
            #      “偏置 L2 正则的增益”与“概念项的增益”分开；VS_reg 自己的退回目标是无正则 VectorScaling
            emit(VSREG, sp_vs, _cv(grid_mu(sp_vs, MU_T1), vfold, Cn), base_vs, P_vs, vtr, vte)
            base_reg, P_reg = results[VSREG]

            if has_c:
                for name, nn in (("T1a", False),) + ((("T1a nonneg", True),) if extras else ()):
                    res = _cv([dict(c, nonneg=nn) for c in grid_mu(sp_t1a, MU_T1)], vfold, Cn)
                    emit(name, sp_t1a, res, base_reg, P_reg, vtr, vte)

            # ---- T2 族：门控训练必须用训练子集内部 3 折 OOF 的文本概率（单格内缓存，避免重训稀疏 LR）
            raw_cache = {}

            def oof_text_raw(Xa, ya, key):
                if key not in raw_cache:
                    out = np.full((len(ya), K), np.nan)
                    for ia, va in m._splits(ya):
                        if len(np.unique(ya[ia])) < 2:
                            continue
                        lri = m.fit_lr(Xa[ia], ya[ia], hp)
                        out[va] = m.full_probs(lri.predict_proba(Xa[va]), lri.classes_)
                    raw_cache[key] = out
                return raw_cache[key]

            def oof_text(Xa, ya, key):
                raw = oof_text_raw(Xa, ya, key)
                return np.where(np.isnan(raw).any(1)[:, None], 1.0 / K, raw)

            plex_oof_tr = oof_text(Xp[ii], yi, "full")
            vtr_g, vte_g = dict(vtr, plex=plex_oof_tr), dict(vte, plex=P_text_te)
            vfold_g, oof_stk = [], []
            for a, b in folds:
                Xa, key = Xp[ii][a], tuple(int(i) for i in a)
                lrb = m.fit_lr(Xa, yi[a], hp)
                plex_b = m.full_probs(lrb.predict_proba(Xp[ii][b]), lrb.classes_)
                vfold_g.append((V(a, plex=oof_text(Xa, yi[a], key)), V(b, plex=plex_b)))
                oof_stk.append(stack_from_oof(raw_cache[key], vtr["lp"][a], yi[a], plex_b, vtr["lp"][b]))
            base_stk = dict(_oof_stats(np.vstack(oof_stk), yv, Cn), tag="static stacking")
            emit("T2a", sp_t2a, _cv(grid_mu(sp_t2a, MU_GATE), vfold_g, Cn), base_stk, P_stk, vtr_g, vte_g)
            emit("T2b", sp_t2b, _cv(grid_mu(sp_t2b, MU_GATE), vfold_g, Cn), base_stk, P_stk, vtr_g, vte_g)

            # ---- T3：代价聚焦损失；按折外 Bayes 代价选 (μ, β, λ)，NLL 护栏相对各自的 λ=0 基线
            #      VS_reg + T3 与 VS_reg 同在 MU_T1 网格上，护栏与比较对象都是 VS_reg
            t3 = [(f"{VSREG} + T3", sp_vs, MU_T1, base_reg, P_reg, vfold, vtr, vte),
                  ("T2b + T3", sp_t2b, MU_GATE, *results["T2b"], vfold_g, vtr_g, vte_g)]
            if extras:
                t3 += [("VectorScaling + T3", sp_vs, [0.0], base_vs, P_vs, vfold, vtr, vte),
                       ("T2a + T3", sp_t2a, MU_GATE, *results["T2a"], vfold_g, vtr_g, vte_g)]
                if has_c:
                    t3.append(("T1a + T3", sp_t1a, MU_T1, *results["T1a"], vfold, vtr, vte))
            for name, sp, mus, base, P_base, vf, v_fit, v_pred in t3:
                sel, fb = _pick_cost_guard(_cv(grid_lam(sp, mus), vf, Cn), base)
                if fb:
                    P_te, ex = P_base, {"fallback": "lambda=0 base (" + base["tag"] + ")"}
                else:
                    par = fit_head(v_fit, dict(sel, Cn=Cn))
                    P_te, g_te = predict_head(par, v_pred)
                    ex = {"fallback": "", **_param_summary(par)}
                    if sp["gate"]:
                        ex["gate_test_mean"] = float(g_te.mean())
                record(name, n, seed, P_te, sel, sel["tag"], _n_params(sp), ex)

            c = lambda name: all_metrics(yte, probs[(name, n, seed)], C)["cost"]  # noqa: E731
            new = list(results) + [k[0] for k in t3]
            print(f"[iter12] n={n} seed={seed} {time.time() - tg:.0f}s | cost: VS={c(VS):.4f} STK={c(STK):.4f} TEXT={c(TEXT):.4f} | "
                  + " ".join(f"{k}={c(k):.4f}" for k in new if (k, n, seed) in probs), flush=True)

    det = pd.DataFrame(rows)
    det["n_seeds"] = det.groupby(["method", "n_train"])["seed"].transform("size")
    hs = pd.DataFrame(hindsight)
    # ---- 汇总表
    summ = det.groupby(["method", "n_train", "kind"])[list(METRICS) + ["oof_nll", "oof_cost"]].agg(["mean", "std"]).reset_index()
    summ.columns = ["_".join(x).rstrip("_") for x in summ.columns]
    summ = summ.merge(det.groupby(["method", "n_train"])["n_seeds"].first().reset_index(), on=["method", "n_train"])
    # ---- 配对检验
    # 配对检验：T1 族 / VS_reg 族的自身基线改为 VS_reg（另报 vs 无正则 VectorScaling 以便与 Task 0 衔接）；
    # T3 组合同时对其 λ=0 基线和 VS_reg / 静态堆叠比较
    fam1 = [x for x in det.method.unique() if x.startswith("T1") or x.startswith(VSREG)]
    t2_new = [x for x in det.method.unique() if x.startswith("T2")]
    pairs = [(VSREG, VS)] + [(x, VSREG) for x in fam1] + [(x, VS) for x in fam1 if x != VSREG] \
        + [(x, STK) for x in t2_new] + [(x, TEXT) for x in t2_new]
    if P_q is not None:
        pairs += [(x, QWEN) for x in det.method.unique() if x != QWEN]
    tests = []
    for meth, base in pairs:
        for (n, seed) in sorted({(r["n_train"], r["seed"]) for r in rows if r["method"] == meth}):
            bkey = (base, 0, 0) if base == QWEN else (base, n, seed)
            if bkey not in probs:
                continue
            for sub, msk in (("all", np.ones(len(yte), bool)), ("no_stem", ~hit)):
                for met, (d, lo, hi) in paired_boot(yte[msk], probs[(meth, n, seed)][msk], probs[bkey][msk], Cn, boot).items():
                    better = lo > 0 if met == "macro_f1" else hi < 0
                    worse = hi < 0 if met == "macro_f1" else lo > 0
                    tests.append({"variant": variant, "method": meth, "baseline": base, "n_train": n, "seed": seed,
                                  "subset": sub, "metric": met, "diff": d, "lo": lo, "hi": hi,
                                  "sig_better": bool(better), "sig_worse": bool(worse)})
    tdf = pd.DataFrame(tests)
    grp = ["method", "baseline", "n_train", "subset", "metric"]
    tdf["n_better"] = tdf.groupby(grp)["sig_better"].transform("sum")
    tdf["n_worse"] = tdf.groupby(grp)["sig_worse"].transform("sum")
    # ---- OOF vs Test 诊断
    newdet = det[det.kind == "new"]
    diag = newdet.groupby(["method", "n_train"]).agg(
        oof_nll=("oof_nll", "mean"), test_nll=("nll", "mean"), oof_cost=("oof_cost", "mean"), test_cost=("cost", "mean"),
        n_fallback=("fallback", lambda s: int((s != "").sum())), n_seeds=("seed", "size")).reset_index()
    for n in sizes:
        sub = newdet[(newdet.n_train == n) & newdet.oof_cost.notna()]
        if len(sub) >= 5 and sub.oof_cost.std() > 0 and sub["cost"].std() > 0:
            diag.loc[diag.n_train == n, "spearman_oof_vs_test_cost"] = float(spearmanr(sub.oof_cost, sub["cost"]).statistic)
    for name, df in (("summary", summ), ("detail", det), ("tests", tdf), ("hindsight", hs), ("oof_vs_test", diag)):
        df.to_csv(os.path.join(OUT, f"iter12_{name}_{variant}{suffix}.csv"), index=False)
    try:                                   # 逐样本测试集概率另行落盘，供后续离线审计（倍率敏感性、跨模型配对）复用
        keys = sorted(probs)
        np.savez_compressed(os.path.join(OUT, f"iter12_probs_{variant}{suffix}.npz"),
                            sample_id=np.array(tid, dtype=str), y=yte.astype(int),
                            method=np.array([k[0] for k in keys], dtype=str), n_train=np.array([k[1] for k in keys], dtype=int),
                            seed=np.array([k[2] for k in keys], dtype=int), P=np.stack([probs[k] for k in keys]))
    except Exception as e:  # noqa: BLE001
        print(f"[iter12] 概率落盘失败（不影响指标表）：{e!r}"[:200], flush=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(f"\n===== 汇总（variant={variant}{suffix}，{time.time() - t0:.0f} s）=====")
    for met in ("cost", "nll", "brier", "acc_bayes", "macro_f1_bayes", "ece"):
        print(f"\n--- {met}（各种子均值；越低越好，准确率/F1 除外）---")
        print(det.groupby(["method", "n_train"])[met].mean().unstack("n_train").round(4).to_string())
    print(f"\n--- 配对自助检验（B={boot}，all 子集；diff = 新方法 − 基线）---")
    g = tdf[tdf.subset == "all"].groupby(grp[:1] + grp[1:3] + ["metric"]).agg(
        diff=("diff", "mean"), lo=("lo", "mean"), hi=("hi", "mean"), better=("sig_better", "sum"), worse=("sig_worse", "sum")).reset_index()
    print(g.round(4).to_string(index=False))
    print("\n--- 去词干子集（218 条）：代价，各种子均值 ---")
    print(hs.groupby(["method", "n_train"])["cost_no_stem"].mean().unstack("n_train").round(4).to_string())
    print("\n--- OOF vs Test 诊断 ---")
    print(diag.round(4).to_string(index=False))
    print("ITER12_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="zs")
    ap.add_argument("--sizes", default="25,50,100,200,300")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--extras", action="store_true", help="附带运行已被淘汰/非重点的对照（T1a nonneg、T1a+T3、T2a+T3、无正则 VS+T3）")
    ap.add_argument("--suffix", default="", help="输出文件名后缀（如 _v2），避免覆盖已审计的正式表")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    selfcheck()
    if not a.selfcheck:
        run(a.variant, [int(x) for x in a.sizes.split(",")], a.boot, a.extras, a.suffix)
    print("EXIT=0")
