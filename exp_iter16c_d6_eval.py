# -*- coding: utf-8 -*-
"""D6 正式评估（exp_iter16c）：只读 exp_iter16 / 16b 的产物，不做任何推理。单线程。

内容（项目组 2026-12-09 批准的 D6 精简矩阵）：
  1. 主表：规则基线、TF-IDF+LR / MiniLM+LR（n ∈ {25,50,100,151} × 3 种子）、Qwen 硬标签（zsf，仅 test），
     以及 Tev1-4B 单主问 / Qwen 原生 logprobs（zslp）/ Qwen 口述 JSON（zsp）三种概率来源的零样本与轻量头
     （VS、VS_reg、T2b、T2b + T3；同 n 同种子）。全量 200 条与去词干子集（词干表已剔除 5 词）并列。
  2. 对称 4B 配对检验：Tev1-4B + M 对 Qwen + M（同 n、同种子、同一批样本），配对自助 B=2000，
     指标 Cost / Acc_b / Macro-F1_b / Brier / NLL / 威胁漏报率；all 与 no_stem 并列。另有族内消融与跨标注量对比。
  3. 倍率敏感性：k ∈ {1,2,3,5,10,20} 下全部方法的指标、主对比的配对区间与胜负反转表。
  4. H1 级联路由：快 = TF-IDF+LR（n ∈ {25,50,100,151} × 3 种子），慢 ∈ {Tev1-4B zs, Qwen-zslp zs}；
     打分器 1-max_p / entropy / bayes_min_risk；阈值 τ 只在训练子集的折外得分上按 30% / 50% 预算选定，固定后报告测试集结果；
     另给按测试集固定比例的描述性 Cost–Latency Pareto。延迟取 iter16_latency.csv（本机空闲实测）。
防泄露：测试集只用于最终汇报；全部超参（LR 的 C / 类别权重、头的 μ、T3 的 β / λ、堆叠权重、路由阈值 τ）只在训练子集或其折外预测上选定。

用法：
  python exp_iter16c_d6_eval.py [--boot 2000] [--selfcheck]
产出：runs/dataset_d6/iter16_{detail,summary,hindsight,tests,ksens_points,reversal,h1_oot,h1_pareto,h1_tests,perclass,confusion,diag}.csv、
      iter16_probs.npz、iter16_report.md
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["PYTHONIOENCODING"] = "utf-8"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exp_iter16_d6_core as c  # noqa: E402
import exp_iter16b_d6_infer as b16  # noqa: E402
from exp_iter16_d6_core import EPS, K, SHORT, TRAIN_SIZES, SEEDS, KS, THR, boot_paired, flags  # noqa: E402

m, i12, DIR = c.m, c.i12, c.DIR
FAM = {"tev1": "Tev1-4B", "qzslp": "Qwen-4B logprobs", "qzsp": "Qwen-4B JSON-probs", "qzsf": "Qwen-4B hard-label", "text": ""}
FILE = {"tev1": "tev1", "qzslp": "zslp", "qzsp": "zsp", "qzsf": "zsf"}                  # 族名 → exp_iter16b 的记录文件
SP_VS, SP_T2B = i12._spec(bias=True), i12._spec(gate=True, bias=True, c4=False)      # 单主问 / logprobs 无概念向量：门控输入不含 c4
ZS, VS, VSREG, STK, T2B, T3, TEXT = "zs", "VS", "VS_reg", "STK", "T2b", "T2b + T3", "tfidf+LR"
HEADS = (VS, VSREG, T2B, T3)
METRICS = ("cost", "acc_bayes", "macro_f1_bayes", "threat_miss_rate", "acc_argmax", "nll", "brier", "ece")
SCORERS = ("1-max_p", "entropy", "bayes_min_risk")
FRACS, BUDGETS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0), (0.3, 0.5)
B2 = os.path.join(m.OUT, "iter14d_clean_latency.csv")


def log(msg):
    print(f"[iter16c] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def name(fam, method, n):
    """键 → 表格里的显示名：模型 + 方法 (n=…)；text 族只显示方法名。"""
    s = FAM[fam] + ("" if method == ZS else f"+{method}")
    return s.lstrip("+") + (f" (n={n})" if n else "")


# ------------------------------------------------------------------ one (model family, n, seed) cell
def select_hp(X, y):
    """与 m.fit_lr(hp=None) 完全相同的内部 3 折 NLL 网格选择，但返回选中的超参（H1 快模型用）。"""
    best, best_nll = m._HP_GRID[0], np.inf
    for cand in m._HP_GRID:
        nll = []
        for tr, va in m._splits(y):
            if len(np.unique(y[tr])) < 2:
                continue
            mdl = m.fit_lr(X[tr], y[tr], cand)
            P = m.full_probs(mdl.predict_proba(X[va]), mdl.classes_)
            nll.append(-np.log(np.clip(P[np.arange(len(va)), y[va]], 1e-9, None)).mean())
        if nll and np.mean(nll) < best_nll:
            best, best_nll = cand, float(np.mean(nll))
    return best


def fit_cell(A, ti_tr, te_pos, ytr, Xp, Xtr, Xt_te, Cn):
    """A = 该概率来源的全部（测试 + 训练池）概率矩阵；ti_tr = 训练样本在 A 中的行号；te_pos = 测试样本在 A 中的行号。
    → {方法: (测试集概率, 记录用的附加信息)}。与 exp_iter12_head_tail.run 的同一代码路径（VS_reg / T2b / T2b + T3）。"""
    lp_all = np.log(np.clip(A, EPS, None))
    yi = np.asarray(ytr)
    lp_tr, p_tr, lp_te, p_te = lp_all[ti_tr], A[ti_tr], lp_all[te_pos], A[te_pos]
    vtr = {"lp": lp_tr, "p": p_tr, "c": np.full((len(yi), 5), 0.5), "y": yi}
    vte = {"lp": lp_te, "p": p_te, "c": np.full((len(te_pos), 5), 0.5), "y": np.zeros(len(te_pos), int)}   # _prep 需要占位标签；预测时不使用
    out = {}
    T0, b0 = m._fit_scale(lp_tr, yi, vector=True)
    out[VS] = (m._softmax(lp_te / T0 + b0), {"selected": f"T={T0:.3f}", "n_params": 1 + K, "fallback": "", "kind": "baseline"})
    lr = m.fit_lr(Xtr, yi)
    hp = (lr.C, lr.class_weight)
    P_text = m.full_probs(lr.predict_proba(Xt_te), lr.classes_)
    out[TEXT] = (P_text, {"selected": f"C={float(hp[0]):g},cw={hp[1]}", "n_params": 0, "fallback": "", "kind": "baseline"})
    P_stk, info = m.stack_probs(Xtr, yi, hp, P_text, lp_tr, lp_te)
    out[STK] = (P_stk, {"selected": f"w={info['stack_w_text']:.1f},T={info['stack_T']:g}", "n_params": 2, "fallback": "", "kind": "baseline"})

    def V(idx, **kw):
        return dict(lp=lp_tr[idx], p=p_tr[idx], c=vtr["c"][idx], y=yi[idx], **kw)

    folds = m._splits(yi)
    vfold = [(V(a), V(b)) for a, b in folds]
    Pv = np.vstack([m._softmax(V(b)["lp"] / t + bb) for (a, b), (t, bb) in
                    zip(folds, [m._fit_scale(V(a)["lp"], yi[a], vector=True) for a, _ in folds])])
    yv = np.concatenate([yi[b] for _, b in folds])
    base_vs = dict(i12._oof_stats(Pv, yv, Cn), tag="VectorScaling")
    sel = {}

    def emit(key, sp, grid, vf, base, P_base, v_fit, v_pred):
        s, fb = i12._pick_nll(i12._cv(grid, vf, Cn), [base])
        if fb:
            P_te, ex = P_base, {"fallback": base["tag"]}
        else:
            par = i12.fit_head(v_fit, dict(s, Cn=Cn))
            P_te, g_te = i12.predict_head(par, v_pred)
            ex = {"fallback": "", **i12._param_summary(par)}
            if sp["gate"]:
                ex["gate_test_mean"], ex["gate_test_sd"] = float(g_te.mean()), float(g_te.std())
        out[key] = (P_te, {**ex, "selected": s["tag"], "n_params": i12._n_params(sp), "oof_nll": s["oof_nll"],
                           "oof_cost": s["oof_cost"], "kind": "new", "fallback_used": bool(fb)})
        sel[key] = s

    emit(VSREG, SP_VS, [dict(spec=SP_VS, mu=mu, lam=0.0, beta=0.0) for mu in i12.MU_T1], vfold, base_vs, out[VS][0], vtr, vte)
    # T2b：门控训练用训练子集内部 3 折 OOF 的文本概率（单格内缓存）
    cache = {}

    def oof_text_raw(Xa, ya, key):
        if key not in cache:
            o = np.full((len(ya), K), np.nan)
            for ia, va in m._splits(ya):
                if len(np.unique(ya[ia])) < 2:
                    continue
                lri = m.fit_lr(Xa[ia], ya[ia], hp)
                o[va] = m.full_probs(lri.predict_proba(Xa[va]), lri.classes_)
            cache[key] = o
        return cache[key]

    def oof_text(Xa, ya, key):
        raw = oof_text_raw(Xa, ya, key)
        return np.where(np.isnan(raw).any(1)[:, None], 1.0 / K, raw)

    vtr_g, vte_g = dict(vtr, plex=oof_text(Xtr, yi, "full")), dict(vte, plex=P_text)
    vfold_g, oof_stk = [], []
    for a, b in folds:
        Xa, key = Xtr[a], tuple(int(i) for i in a)
        lrb = m.fit_lr(Xa, yi[a], hp)
        plex_b = m.full_probs(lrb.predict_proba(Xtr[b]), lrb.classes_)
        vfold_g.append((V(a, plex=oof_text(Xa, yi[a], key)), V(b, plex=plex_b)))
        oof_stk.append(i12.stack_from_oof(cache[key], lp_tr[a], yi[a], plex_b, lp_tr[b]))
    base_stk = dict(i12._oof_stats(np.vstack(oof_stk), yv, Cn), tag="static stacking")
    emit(T2B, SP_T2B, [dict(spec=SP_T2B, mu=mu, lam=0.0, beta=0.0) for mu in i12.MU_GATE], vfold_g, base_stk, P_stk, vtr_g, vte_g)
    # T3：代价聚焦损失；按折外 Bayes 代价选 (μ, β, λ)，NLL 护栏相对 T2b
    grid_lam = [dict(spec=SP_T2B, mu=mu, lam=lm, beta=bt) for mu in i12.MU_GATE for bt in i12.BETAS for lm in i12.LAMBDAS[1:]]
    s3, fb3 = i12._pick_cost_guard(i12._cv(grid_lam, vfold_g, Cn), sel[T2B])
    if fb3:
        P_te, ex = out[T2B][0], {"fallback": "lambda=0 base (" + sel[T2B]["tag"] + ")"}
    else:
        par = i12.fit_head(vtr_g, dict(s3, Cn=Cn))
        P_te, g_te = i12.predict_head(par, vte_g)
        ex = {"fallback": "", **i12._param_summary(par), "gate_test_mean": float(g_te.mean())}
    out[T3] = (P_te, {**ex, "selected": s3["tag"], "n_params": i12._n_params(SP_T2B), "oof_nll": s3["oof_nll"],
                      "oof_cost": s3["oof_cost"], "kind": "new", "fallback_used": bool(fb3)})
    return out, {"hp": hp, "folds": len(folds)}


# ------------------------------------------------------------------ probability sources（全部只读）
def load_llm(mode):
    """→ (全部 351 行对齐的概率矩阵〔缺失行 = NaN〕, 延迟向量, 统计)。"""
    test, pool = c.load_frame()
    pos = {s: i for i, s in enumerate(pd.concat([test.sample_id, pool.sample_id]))}
    path = os.path.join(DIR, b16.PATH[FILE[mode]])
    latest, n_lines = {}, 0
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            n_lines += 1
            try:
                r = json.loads(l)
            except ValueError:
                continue
            latest[r["sample_id"]] = r
    A, lat = np.full((len(pos), K), np.nan), np.full(len(pos), np.nan)
    good = 0
    rm = FILE[mode]                                                  # 记录文件里的 mode 字段
    for s, r in latest.items():
        if b16.ok_record(r):
            if rm == "zsf":
                p = np.full(K, 1e-6)
                p[int(r["label"])] = 1.0
            else:
                p = np.array(r["P"], float)
            A[pos[s]], lat[pos[s]], good = p / p.sum(), r.get("latency_s", np.nan), good + 1
    errs = [r.get("error") or ("parse_fail" if rm == "zsf" and int(r.get("label", -1)) < 0 else
                               ("parse_fail" if rm == "zsp" and not r.get("parse_ok") else "")) for r in latest.values()
              if not b16.ok_record(r)]
    errs = [e for e in errs if e]
    return A, lat, {"n_test_ok": int((~np.isnan(A[:c.N_TEST])).any(1).sum()), "n_pool_ok": int((~np.isnan(A[c.N_TEST:])).any(1).sum()),
                    "n_lines": n_lines, "n_latest_invalid": len(errs), "errors": sorted(set(errs))[:6],
                    "n_test_att": int(sum(pos[s] < c.N_TEST for s in latest if s in pos)),
                    "n_pool_att": int(sum(pos[s] >= c.N_TEST for s in latest if s in pos))}


# ------------------------------------------------------------------ paired tests
def common(ia, ib):
    """两组测试行号的交集及各自下标（行号均已排序且唯一）。"""
    cm, ja, jb = np.intersect1d(ia, ib, return_indices=True)
    return cm, ja, jb


def route_scores(P, Cn):
    Pc = np.clip(P, 1e-9, None)
    return {"1-max_p": 1.0 - P.max(1), "entropy": -(Pc * np.log(Pc)).sum(1) / np.log(K), "bayes_min_risk": (P @ Cn).min(1)}


def route_top_frac(s, r):
    out = np.zeros(len(s), bool)
    k = int(round(r * len(s)))
    if k > 0:
        out[np.argsort(-s, kind="stable")[:k]] = True
    return out


def perclass_rows(model, y, yh, Cn):
    tot, out = float(Cn[y, yh].sum()), []
    for k in range(K):
        mk = y == k
        if not mk.any():
            continue
        cnt = np.bincount(yh[mk], minlength=K)
        wrong = np.where(np.arange(K) == k, -1, cnt)
        top = int(np.argmax(wrong))
        out.append({"model": model, "y_true": SHORT[k], "n": int(mk.sum()), "recall_bayes": float((yh[mk] == k).mean()),
                    "pred_threat_rate": float(THR[yh[mk]].mean()),
                    "threat_miss_rate": float((~THR[yh[mk]]).mean()) if THR[k] else np.nan,
                    "cost_mean": float(Cn[y[mk], yh[mk]].mean()), "cost_share": float(Cn[y[mk], yh[mk]].sum() / tot),
                    "top_confusion": SHORT[top] if cnt[top] > 0 else "", "top_confusion_n": int(max(cnt[top], 0))})
    return out


def confusion_rows(model, y, yh, Cn):
    return [{"model": model, "y_true": SHORT[a], "y_pred": SHORT[b], "count": int(((y == a) & (yh == b)).sum()),
             "unit_cost": float(Cn[a, b]), "cost_total": float(Cn[a, b] * ((y == a) & (yh == b)).sum())}
            for a in range(K) for b in range(K) if ((y == a) & (yh == b)).any()]


def md_table(df, floatfmt="{:.4f}"):
    df = df.copy()
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else
                                        ("-" if isinstance(v, (float, np.floating)) else str(v)) for v in r.tolist()) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def run(boot):
    t0 = time.time()
    test, pool = c.load_frame()
    NT = c.N_TEST
    C, Cn = c.cmatrix(), c.cn(5)
    yte, ypo = test.y.to_numpy(int), pool.y.to_numpy(int)
    hit = c.stem_hits(test.state, yte)
    feats = c.build_features(test, pool)
    Xp, Xt = feats["tfidf"]
    textP = c.load_text_probs()
    S, rows, hs, stats = {}, [], [], {}

    def put(key, ia, P):
        S[key] = (np.asarray(ia, int), np.asarray(P, float))

    def rec(key, model, kind, P, extra=None, npar=np.nan):
        y = yte[S[key][0]]
        mt = {**i12.all_metrics(y, P, C), "threat_miss_rate": c.dec_metrics(y, np.argmin(P @ C, 1), C)["threat_miss_rate"]}
        rows.append({"model": model, "method": key[1], "n_train": key[2], "seed": key[3], "kind": kind, "n_params": npar,
                     "n_test": len(y), **mt, **{k: v for k, v in (extra or {}).items() if k in
                                                ("oof_nll", "oof_cost", "selected", "fallback", "fallback_used", "gate_test_mean", "n_train_used")}})
        h = {"model": model, "method": key[1], "n_train": key[2], "seed": key[3]}
        for nm, msk in (("no_stem", ~hit[S[key][0]]), ("stem", hit[S[key][0]])):
            h.update({f"{k}_{nm}": v for k, v in i12.all_metrics(y[msk], P[msk], C).items() if k in METRICS})
        hs.append(h)

    # ---- 文本基线与规则
    ia_all = np.arange(NT)
    put(("text", "rule lexicon", 0, 0), ia_all, c.rule_probs(test.state))
    rec(("text", "rule lexicon", 0, 0), "rule lexicon", "baseline", S[("text", "rule lexicon", 0, 0)][1], npar=0)
    for kind in ("tfidf", "minilm"):
        for n in TRAIN_SIZES:
            for seed in (SEEDS if n < c.N_POOL else SEEDS[:1]):   # n = 整个训练池：各种子训练集相同（仅行序不同），只算 1 个种子
                P = textP[(f"{kind}+LR", n, seed)]
                put(("text", f"{kind}+LR", n, seed), ia_all, P)
                rec(("text", f"{kind}+LR", n, seed), f"{kind}+LR", "baseline", P, npar=0)
    log(f"测试集去词干：直出 {int(hit.sum())} / 去词干 {int((~hit).sum())}（其中 OTHER {int((~hit & (yte == 7)).sum())}）")
    stats["n_other_no_stem"] = int((~hit & (yte == 7)).sum())

    # ---- LLM 概率来源
    complete = True
    for fam in ("tev1", "qzslp", "qzsp", "qzsf"):
        A, lat, st = load_llm(fam)
        stats[fam] = st
        need_pool = fam != "qzsf"
        n_need = NT + (c.N_POOL if need_pool else 0)
        att = st["n_test_att"] + (st["n_pool_att"] if need_pool else 0)
        valid = st["n_test_ok"] + (st["n_pool_ok"] if need_pool else 0)
        ok = att == n_need and valid >= 0.8 * n_need          # 完整 = 每条样本都已推理；解析失败按既有口径排除，但有效记录不得低于 80%
        complete &= ok
        print(f"[iter16c|{fam}] 已推理 {att}/{n_need}（test {st['n_test_att']}/{NT}，pool {st['n_pool_att']}/{c.N_POOL if need_pool else 0}）| "
              f"有效 {valid}/{n_need} | {'COMPLETE' if ok else 'PARTIAL（仅供中间参考，不作最终判定）'} | 最新无效记录 {st['n_latest_invalid']} {st['errors']}",
              flush=True)
        if st["n_test_ok"] == 0:
            continue
        te_ok = ~np.isnan(A[:NT]).any(1)
        ia = np.where(te_ok)[0]
        model = FAM[fam]
        if fam == "qzsf":
            put((fam, ZS, 0, 0), ia, A[ia])
            rec((fam, ZS, 0, 0), model, "baseline", A[ia], npar=0)
            continue
        put((fam, ZS, 0, 0), ia, A[ia])
        rec((fam, ZS, 0, 0), model, "baseline", A[ia], npar=0)
        stats[fam]["latency_median_s"] = float(np.nanmedian(lat[:NT][te_ok]))
        if not ok:
            continue
        for n in TRAIN_SIZES:
            for seed in (SEEDS if n < c.N_POOL else SEEDS[:1]):
                ii = pool.index.get_indexer(m._sub(pool, n, seed).index)
                ii = ii[~np.isnan(A[NT + ii]).any(1)]            # 训练池里无有效概率的行不参与拟合
                res, info = fit_cell(A, NT + ii, ia, ypo[ii], Xp, Xp[ii], Xt[ia], Cn)
                for meth, (P, ex) in res.items():
                    if meth == TEXT:                              # 与文本基线同一模型：核对两条代码路径逐值一致
                        if len(ii) == n:
                            assert np.allclose(P, S[("text", TEXT, n, seed)][1][ia]), "TF-IDF+LR 两条代码路径结果不一致"
                        continue
                    put((fam, meth, n, seed), ia, P)
                    rec((fam, meth, n, seed), model, ex["kind"], P, {**ex, "n_train_used": len(ii)}, npar=ex["n_params"])
                if seed == SEEDS[0]:
                    log(f"{fam} n={n}: " + " ".join(f"{k}={i12.all_metrics(yte[ia], res[k][0], C)['cost']:.4f}" for k in HEADS))
    if not complete:
        print("ITER16C_PARTIAL：有模型未跑完，结果只写 *_partial 文件，不作最终判定", flush=True)
    det, hs = pd.DataFrame(rows), pd.DataFrame(hs)
    yf = yte                                               # 以下检验一律要求全部模型测试集完整
    keys = sorted(S)

    # ---- k 敏感性点表（全部方法 × k）
    kp = []
    for key in keys:
        ia, P = S[key]
        for k in KS:
            r = {"model": FAM[key[0]], "method": key[1], "n_train": key[2], "seed": key[3], "k": k, "n_test": len(ia)}
            for sub, msk in (("all", np.ones(len(ia), bool)), ("no_stem", ~hit[ia])):
                r.update({f"{a}_{sub}": v for a, v in c.point_metrics(yf[ia][msk], P[msk], c.cn(k)).items() if a in
                          ("cost", "acc_bayes", "macro_f1_bayes", "threat_miss_rate")})
            kp.append(r)
    kp = pd.DataFrame(kp)

    # ---- 配对检验（a − b）：每个 (种子, k, 子集) 一行
    pairs = []

    def add(pair, ka, kb, n, seed):
        if ka in S and kb in S:
            pairs.append({"pair": pair, "ka": ka, "kb": kb, "n": n, "seed": seed})

    for fam in ("tev1", "qzslp", "qzsp"):
        if (fam, ZS, 0, 0) not in S:
            continue
        for n in TRAIN_SIZES:
            for seed in SEEDS:
                for a, b in ((VSREG, VS), (T2B, STK), (T2B, VSREG), (T2B, T3), (T3, T2B), (T3, VSREG), (VSREG, ZS), (T2B, ZS)):
                    add(f"{FAM[fam]}: {a} vs {b}", (fam, a, n, seed), (fam, b, n, seed), n, seed)
                for a in (ZS, VSREG, T2B):
                    add(f"{FAM[fam]}+{a} vs tfidf+LR (同 n)", (fam, a, n, seed), ("text", TEXT, n, seed), n, seed)
                    add(f"{FAM[fam]}+{a} vs minilm+LR (同 n)", (fam, a, n, seed), ("text", "minilm+LR", n, seed), n, seed)
    for a in (ZS,) + HEADS:
        for n in ([0] if a == ZS else TRAIN_SIZES):
            for seed in ([0] if a == ZS else SEEDS):
                if a == ZS and seed == 0:
                    add(f"Tev1-4B vs Qwen logprobs (zs)", ("tev1", ZS, 0, 0), ("qzslp", ZS, 0, 0), 0, 0)
                    add(f"Tev1-4B vs Qwen JSON-probs (zs)", ("tev1", ZS, 0, 0), ("qzsp", ZS, 0, 0), 0, 0)
                    add(f"Tev1-4B vs Qwen hard-label (zs)", ("tev1", ZS, 0, 0), ("qzsf", ZS, 0, 0), 0, 0)
                    continue
                add(f"Tev1-4B+{a} vs Qwen logprobs+{a}", ("tev1", a, n, seed), ("qzslp", a, n, seed), n, seed)
                add(f"Tev1-4B+{a} vs Qwen JSON-probs+{a}", ("tev1", a, n, seed), ("qzsp", a, n, seed), n, seed)
    for seed in SEEDS:                                      # 跨标注量：零样本 / 极少标签 的 Tev1-4B 对 全量训练池的文本基线
        add(f"Tev1-4B zs vs rule lexicon", ("tev1", ZS, 0, 0), ("text", "rule lexicon", 0, 0), 0, seed)
        for kind in ("tfidf+LR", "minilm+LR"):
            add(f"Tev1-4B zs vs {kind} (n=151)", ("tev1", ZS, 0, 0), ("text", kind, 151, seed), 0, seed)
            add(f"Tev1-4B+VS_reg (n=25) vs {kind} (n=151)", ("tev1", VSREG, 25, seed), ("text", kind, 151, seed), 25, seed)
            add(f"Tev1-4B+T2b (n=100) vs {kind} (n=151)", ("tev1", T2B, 100, seed), ("text", kind, 151, seed), 100, seed)
            add(f"Qwen logprobs+T2b (n=100) vs {kind} (n=151)", ("qzslp", T2B, 100, seed), ("text", kind, 151, seed), 100, seed)
    tests = []
    for pr in pairs:
        (ia, Pa), (ib, Pb) = S[pr["ka"]], S[pr["kb"]]
        cm, ja, jb = common(ia, ib)
        for k in KS:
            Ck = c.cn(k)
            for sub, msk in (("all", np.ones(len(cm), bool)), ("no_stem", ~hit[cm])):
                A_, B_ = Pa[ja][msk], Pb[jb][msk]
                ma, mb = c.point_metrics(yf[cm][msk], A_, Ck), c.point_metrics(yf[cm][msk], B_, Ck)
                for met, (d, lo, hi) in boot_paired(yf[cm][msk], A_, B_, Ck, boot).items():
                    tests.append({"pair": pr["pair"], "a": name(*pr["ka"][:3]), "b": name(*pr["kb"][:3]), "n_a": pr["ka"][2], "n_b": pr["kb"][2],
                                  "seed": pr["seed"], "k": k, "subset": sub, "metric": met, "diff": d, "lo": lo, "hi": hi,
                                  "sig_a_better": flags(met, lo, hi)[0], "sig_a_worse": flags(met, lo, hi)[1], "n": int(msk.sum()),
                                  **{f"a_{x}": ma[x] for x in c.POINT}, **{f"b_{x}": mb[x] for x in c.POINT}})
    tdf = pd.DataFrame(tests)
    g = tdf.groupby(["pair", "subset", "n_a", "k", "metric"])
    tdf["n_seeds"] = g["seed"].transform("nunique")
    tdf["n_better"], tdf["n_worse"] = g["sig_a_better"].transform("sum").astype(int), g["sig_a_worse"].transform("sum").astype(int)
    rev = c.reversal_table(tdf)
    log(f"配对检验完成：{len(tdf)} 行（{time.time() - t0:.0f} s）")

    # ---- 汇总 / 诊断
    summ = det.groupby(["model", "method", "n_train", "kind"])[list(METRICS)].agg(["mean", "std"]).reset_index()
    summ.columns = ["_".join(x).rstrip("_") for x in summ.columns]
    summ = summ.merge(det.groupby(["model", "method", "n_train"]).agg(n_seeds=("seed", "size"), n_params_mean=("n_params", "mean")).reset_index(),
                      on=["model", "method", "n_train"])
    hsm = hs.groupby(["model", "method", "n_train"])[[f"{x}_{s}" for x in ("cost", "acc_bayes", "macro_f1_bayes", "nll") for s in ("no_stem", "stem")]].mean().reset_index()
    summ = summ.merge(hsm, on=["model", "method", "n_train"])
    new = det[det.kind == "new"]
    diag = new.groupby(["model", "method", "n_train"]).agg(
        oof_nll=("oof_nll", "mean"), test_nll=("nll", "mean"), oof_cost=("oof_cost", "mean"), test_cost=("cost", "mean"),
        n_fallback=("fallback_used", "sum"), gate_test_mean=("gate_test_mean", "mean"), n_seeds=("seed", "size")).reset_index()

    # ---- H1：TF-IDF+LR → 慢模型
    oot, pareto, htests = h1(test, pool, S, yte, hit, Xp, Xt, boot, complete)
    log(f"H1 完成：oot {len(oot)} 行 / pareto {len(pareto)} 行（{time.time() - t0:.0f} s）")

    # ---- 逐类拆解与混淆（选定模型）
    pcls, confs = [], []
    for key in keys:
        if key[1] in (ZS, "rule lexicon") or (key[1] in (VSREG, T2B) and key[2] in (25, 151)) or (key[1] == "minilm+LR" and key[2] == 151):
            ia, P = S[key]
            yh = np.argmin(P @ Cn, 1)
            pcls += perclass_rows(name(*key[:3]), yte[ia], yh, Cn)
            if key[1] in (ZS, VSREG) or key[0] == "text":
                confs += confusion_rows(name(*key[:3]), yte[ia], yh, Cn)

    sfx = "" if complete else "_partial"
    for nm, df in (("summary", summ), ("detail", det), ("hindsight", hs), ("tests", tdf), ("ksens_points", kp), ("reversal", rev),
                   ("h1_oot", pd.DataFrame(oot)), ("h1_pareto", pd.DataFrame(pareto)), ("h1_tests", pd.DataFrame(htests)),
                   ("perclass", pd.DataFrame(pcls)), ("confusion", pd.DataFrame(confs)), ("diag", diag)):
        df.to_csv(os.path.join(DIR, f"iter16_{nm}{sfx}.csv"), index=False)
    np.savez_compressed(os.path.join(DIR, f"iter16_probs{sfx}.npz"), key=np.array(["|".join(map(str, k)) for k in keys], dtype=str),
                        test_pos=np.concatenate([S[k][0] for k in keys]), split=np.concatenate([[k[0]] * len(S[k][0]) for k in keys]),
                        P=np.concatenate([S[k][1] for k in keys], 0), y=yte.astype(int), no_stem=(~hit).astype(int))
    report(summ, tdf, rev, pd.DataFrame(oot), pd.DataFrame(pareto), diag, stats, hit, complete, boot)
    print("ITER16C_DONE" + ("" if complete else "_PARTIAL") + f" ({time.time() - t0:.0f} s)", flush=True)
    return 0 if complete else 3


# ------------------------------------------------------------------ H1 cascade
def h1(test, pool, S, yte, hit, Xp, Xt, boot, complete):
    NT, Cn = c.N_TEST, c.cn(5)
    lat = pd.read_csv(os.path.join(DIR, "iter16_latency.csv")).set_index("key") if os.path.exists(os.path.join(DIR, "iter16_latency.csv")) else None

    def t_of(key, fallback):
        return float(lat.loc[key, "latency_median_s"]) if lat is not None and key in lat.index and np.isfinite(lat.loc[key, "latency_median_s"]) else fallback

    slow = {}
    for fam, key, nm in (("tev1", "tev1_s1q", "Tev1-4B zs"), ("qzslp", "qzslp", "Qwen-4B logprobs zs")):
        k = (fam, ZS, 0, 0)
        if k in S and len(S[k][0]) == NT:
            slow[nm] = (S[k][1], t_of(key, None))
    fast, cache = [], {}
    for n in TRAIN_SIZES:
        for seed in (SEEDS if n < c.N_POOL else SEEDS[:1]):          # n = 整个训练池时各种子的训练集完全相同
            ii = pool.index.get_indexer(m._sub(pool, n, seed).index)
            ytr = pool.y.to_numpy(int)[ii]
            hp = select_hp(Xp[ii], ytr)
            mdl = m.fit_lr(Xp[ii], ytr, hp)
            t0 = time.time()
            P_fast = m.full_probs(mdl.predict_proba(Xt), mdl.classes_)
            t_fast = (time.time() - t0) / Xt.shape[0]
            if lat is not None and "tfidf" in lat.index and np.isfinite(lat.loc["tfidf", "latency_median_s"]):
                t_fast = float(lat.loc["tfidf", "latency_median_s"])
            oof = np.full((len(ytr), K), np.nan)
            for tr, va in m._splits(ytr):
                if len(np.unique(ytr[tr])) < 2:
                    continue
                fm = m.fit_lr(Xp[ii][tr], ytr[tr], hp)
                oof[va] = m.full_probs(fm.predict_proba(Xp[ii][va]), fm.classes_)
            ok = ~np.isnan(oof).any(1)
            if ok.sum() < 10:
                continue
            fast.append({"n": n, "seed": seed, "P_fast": P_fast, "oof": oof[ok], "t_fast": t_fast, "hp": hp})
    if not slow or not fast:
        return [], [], []
    oot, pareto, tests = [], [], []
    for k in KS:
        Ck = c.cn(k)
        for nm, (P_slow, t_slow) in slow.items():
            yb = np.argmin(P_slow @ Ck, 1)
            for f in fast:
                ya = np.argmin(f["P_fast"] @ Ck, 1)
                so, st = route_scores(f["oof"], Ck), route_scores(f["P_fast"], Ck)
                base = {"k": k, "slow": nm, "n_train": f["n"], "seed": f["seed"], "t_fast_s": f["t_fast"], "t_slow_s": t_slow,
                        "cost_all_fast": float(Ck[yte, ya].mean()), "cost_all_slow": float(Ck[yte, yb].mean()),
                        "threat_miss_all_fast": c.dec_metrics(yte, ya, Ck)["threat_miss_rate"],
                        "threat_miss_all_slow": c.dec_metrics(yte, yb, Ck)["threat_miss_rate"]}
                for sk in SCORERS:
                    if k == 5:                                             # 描述性：按测试集固定比例（并列按原顺序）
                        for r in FRACS:
                            rt = route_top_frac(st[sk], r)
                            yh = np.where(rt, yb, ya)
                            rr = float(rt.mean())
                            pareto.append({**base, "scorer": sk, "route_frac": r, "route_rate": rr, "n_routed": int(rt.sum()),
                                           **c.dec_metrics(yte, yh, Ck), "avg_latency_s": f["t_fast"] + rr * t_slow if t_slow else np.nan,
                                           "latency_reduction_pct": 100.0 * (1.0 - (f["t_fast"] + rr * t_slow) / t_slow) if t_slow else np.nan})
                    for b in BUDGETS:                                      # 严格 OOT：τ 只在训练子集折外得分上选
                        tau = float(np.quantile(so[sk], 1.0 - b))
                        rt = st[sk] >= tau
                        yh = np.where(rt, yb, ya)
                        rr = float(rt.mean())
                        rec = {**base, "scorer": sk, "budget": b, "tau": tau, "oof_route_rate": float((so[sk] >= tau).mean()),
                               "route_rate": rr, "n_routed": int(rt.sum()), **c.dec_metrics(yte, yh, Ck),
                               "avg_latency_s": f["t_fast"] + rr * t_slow if t_slow else np.nan,
                               "latency_reduction_pct": 100.0 * (1.0 - (f["t_fast"] + rr * t_slow) / t_slow) if t_slow else np.nan}
                        for tag, Pbase, ybase in (("vs_all_fast", f["P_fast"], ya), ("vs_all_slow", P_slow, yb)):
                            for met, (d, lo, hi) in boot_paired(yte, np.where(rt[:, None], P_slow, f["P_fast"]), Pbase, Ck, boot, ya=yh, yb=ybase).items():
                                rec.update({f"{met}_{tag}_diff": d, f"{met}_{tag}_lo": lo, f"{met}_{tag}_hi": hi})
                                tests.append({"slow": nm, "n_train": f["n"], "seed": f["seed"], "scorer": sk, "budget": b, "k": k,
                                              "vs": tag, "metric": met, "diff": d, "lo": lo, "hi": hi,
                                              "sig_a_better": flags(met, lo, hi)[0], "sig_a_worse": flags(met, lo, hi)[1], "n": NT})
                        oot.append(rec)
    return oot, pareto, tests


# ------------------------------------------------------------------ report
def report(summ, tdf, rev, oot, pareto, diag, stats, hit, complete, boot):
    NT = c.N_TEST
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 600)
    lat = pd.read_csv(os.path.join(DIR, "iter16_latency.csv")) if os.path.exists(os.path.join(DIR, "iter16_latency.csv")) else None
    L = [f"# D6 正式实验结果（OSHA Severe Injury Reports · 能源行业子集 · 2015–2023 · Event 代码前缀 8 类）", "",
         f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}；状态：**{'完整' if complete else '不完整（PARTIAL，不作最终判定）'}**；"
         f"d6_frame.csv sha256 = `{c.sha256(c.FRAME_PATH)[:16]}`", "",
         "任务口径：事故叙述文本的自动定因 / 分诊（不是事发前预测）。训练池 2015–2021 抽 151 条 → 测试 2022–2023 抽 200 条（严格按年 OOT）。", "",
         "## 1. 完整性", "",
         "| 来源 | 测试集有效 | 训练池有效 | 最新无效记录 | 推理记录中位延迟 (s) |", "|---|---|---|---|---|"]
    for fam in ("tev1", "qzslp", "qzsp", "qzsf"):
        st = stats.get(fam)
        if st:
            L.append(f"| {FAM[fam]} | {st['n_test_ok']} / {NT}（已推理 {st['n_test_att']}） | {st['n_pool_ok']} / {c.N_POOL}（已推理 {st['n_pool_att']}） | "
                     f"{st['n_latest_invalid']} {st['errors'] or ''} | {st.get('latency_median_s', float('nan')):.1f} |")
    L += ["", f"去词干子集（词干表已剔除 flash / \\bgas / \\bskin / \\beye / amputat）：测试集直出 {int(hit.sum())} 条，**去词干 {int((~hit).sum())} 条**"
          f"（其中 OTHER {stats.get('n_other_no_stem', 0)} 条，OTHER 无词干恒归入去词干）。该子集偏小，区间会明显更宽。", ""]
    # 主表
    L += ["## 2. 主表（各种子均值；全量测试集 200 条 | 去词干子集代价）", ""]
    t = summ.copy()
    t["方法"] = [f"{mo}{'' if me in (ZS, mo, 'rule lexicon', 'tfidf+LR', 'minilm+LR') else f'+{me}'}{f' (n={n})' if n else ''}"
                 for mo, me, n in zip(t.model, t.method, t.n_train)]
    t = t[["方法", "n_seeds", "n_params_mean", "cost_mean", "cost_std", "acc_bayes_mean", "macro_f1_bayes_mean", "threat_miss_rate_mean",
           "nll_mean", "brier_mean", "ece_mean", "cost_no_stem", "nll_no_stem"]].rename(columns={
        "n_seeds": "种子数", "n_params_mean": "头参数", "cost_mean": "Cost", "cost_std": "Cost_sd", "acc_bayes_mean": "Acc_b",
        "macro_f1_bayes_mean": "F1_b", "threat_miss_rate_mean": "威胁漏报", "nll_mean": "NLL", "brier_mean": "Brier", "ece_mean": "ECE",
        "cost_no_stem": "Cost|去词干", "nll_no_stem": "NLL|去词干"})
    L += [md_table(t), "", "## 3. 配对检验（a − b；B=%d；k=5）" % boot, "",
          "方向：Cost / 威胁漏报 / NLL / Brier 负 = a 更好；Acc_b / F1_b 正 = a 更好。“n_better / n_worse”为各种子中 95% 区间不含 0 的个数（种子数列）。"
          "“差 / 下界 / 上界”为各种子区间端点的平均，只作阅读辅助；逐种子区间见 iter16_tests.csv。", ""]
    ren = {"pair": "对比", "metric": "指标", "diff": "差", "lo": "下界", "hi": "上界", "better": "n_better", "worse": "n_worse", "seeds": "种子数"}

    def ptab(sel, title):
        x = tdf[(tdf.subset == "all") & (tdf.k == 5) & tdf.pair.str.contains(sel)]
        if not len(x):
            return [f"### {title}", "", "（无）", ""]
        gg = x.groupby(["pair", "metric"]).agg(diff=("diff", "mean"), lo=("lo", "mean"), hi=("hi", "mean"), better=("sig_a_better", "sum"),
                                               worse=("sig_a_worse", "sum"), seeds=("n_seeds", "first")).reset_index()
        return [f"### {title}", "", md_table(gg.rename(columns=ren)), ""]

    L += ptab(r"vs Qwen", "3.1 对称 4B 配对：Tev1-4B 对 Qwen（同 n、同种子、同一批样本；全量测试集）")
    L += ptab(r"vs minilm|vs tfidf|vs rule", "3.2 概率模型对文本基线：同标注量与跨标注量（全量测试集）")
    x = tdf[(tdf.subset == "no_stem") & (tdf.k == 5) & tdf.pair.str.contains(r"vs Qwen|vs minilm|vs tfidf|vs rule")]
    if len(x):
        gg = x.groupby(["pair", "metric"]).agg(diff=("diff", "mean"), lo=("lo", "mean"), hi=("hi", "mean"), better=("sig_a_better", "sum"),
                                               worse=("sig_a_worse", "sum"), seeds=("n_seeds", "first")).reset_index()
        L += ["### 3.3 同上两类对比在去词干子集上的结果", "", md_table(gg.rename(columns=ren)), ""]
    L += ptab(r": ", "3.4 族内消融：轻量头对各自基线（全量测试集）")
    L += ["## 4. 倍率敏感性（k = 高危漏报倍率）与胜负反转", ""]
    rv = rev[(rev.subset == "all")]
    L += [f"- all 子集上出现胜负反转（同一对比在不同 k 下分别出现各种子一致的显著更好与显著更差）的组数：**{int(rv.reversal.sum())}** / {len(rv)}", ""]
    L += [md_table(rev[rev.reversal][["pair", "n_a", "metric", "status_by_k"]]) if rv.reversal.any() else "（无反转）", ""]
    kp = pd.read_csv(os.path.join(DIR, "iter16_ksens_points%s.csv" % ("" if complete else "_partial")))
    kp = kp.groupby(["model", "method", "n_train", "k"])[["cost_all", "acc_bayes_all", "macro_f1_bayes_all", "threat_miss_rate_all", "cost_no_stem"]].mean().reset_index()
    wide = kp.pivot_table(index=["model", "method", "n_train"], columns="k", values="cost_all").reset_index()
    wide["方法"] = (wide.model + wide.method.map(lambda s: "" if s == ZS else f"+{s}") + wide.n_train.map(lambda n: f" (n={n})" if n else "")).str.lstrip("+")
    L += ["全量测试集代价（各种子均值）随 k 的变化：", "", md_table(wide[["方法"] + list(KS)]), "",
          f"逐 k 的配对区间见 iter16_tests.csv（{len(tdf)} 行），逐 k 的点估计见 iter16_ksens_points.csv。", ""]
    # H1
    L += ["## 5. H1 风险感知级联路由（快 = TF-IDF+LR；慢 = 零样本 4B；τ 只在训练子集折外得分上按预算选定）", ""]
    if len(oot):
        o5 = oot[oot.k == 5]
        g = o5.groupby(["slow", "n_train", "scorer", "budget"]).agg(
            route_rate=("route_rate", "mean"), cost=("cost", "mean"), cost_all_fast=("cost_all_fast", "mean"), cost_all_slow=("cost_all_slow", "mean"),
            threat_miss_rate=("threat_miss_rate", "mean"), threat_miss_all_fast=("threat_miss_all_fast", "mean"),
            threat_miss_all_slow=("threat_miss_all_slow", "mean"), avg_latency_s=("avg_latency_s", "mean"),
            latency_reduction_pct=("latency_reduction_pct", "mean"), f1=("macro_f1_bayes", "mean"),
            cost_vs_all_slow_diff=("cost_vs_all_slow_diff", "mean"), cost_vs_all_slow_lo=("cost_vs_all_slow_lo", "mean"),
            cost_vs_all_slow_hi=("cost_vs_all_slow_hi", "mean")).reset_index()
        L += [md_table(g.rename(columns={"slow": "慢模型", "n_train": "快模型 n", "scorer": "打分器", "budget": "预算", "route_rate": "实际路由率",
                                         "cost": "Cost", "cost_all_fast": "全快 Cost", "cost_all_slow": "全慢 Cost", "threat_miss_rate": "威胁漏报",
                                         "threat_miss_all_fast": "全快漏报", "threat_miss_all_slow": "全慢漏报", "avg_latency_s": "平均延迟 s",
                                         "latency_reduction_pct": "延迟降幅 %", "f1": "F1_b", "cost_vs_all_slow_diff": "Cost−全慢",
                                         "cost_vs_all_slow_lo": "下界", "cost_vs_all_slow_hi": "上界"})), "",
              "区间列为各种子区间端点的平均，只作阅读辅助；逐种子区间见 iter16_h1_oot.csv / iter16_h1_tests.csv。", ""]
    else:
        L += ["（H1 未生成：慢模型测试集不完整或延迟表缺失）", ""]
    # 延迟
    L += ["## 6. 延迟（本机空闲、逐条计时；30 条分层测试样本，3 次预热）", ""]
    if lat is not None:
        L += [md_table(lat[["model", "key", "params", "quant", "n_calls", "latency_median_s", "latency_p90_s", "input_tokens_mean", "output_tokens_mean"]]), ""]
    if os.path.exists(B2):
        b2 = pd.read_csv(B2)
        b2 = b2[b2.n_calls > 0][["model", "key", "latency_median_s", "latency_p90_s", "input_tokens_mean"]].rename(columns={"latency_median_s": "中位 s", "latency_p90_s": "P90 s"})
        L += ["PHMSA（D5）B2 纯净空闲基准，供并排参考（输入长度与模板不同，绝对值不可直接比较）：", "", md_table(b2), ""]
    L += ["## 7. OOF 与测试集诊断（轻量头；n_fallback 为退回简单基线的格数）", "", md_table(diag.rename(columns={
        "model": "模型", "method": "方法", "n_train": "n", "oof_nll": "OOF NLL", "test_nll": "测试 NLL", "oof_cost": "OOF Cost",
        "test_cost": "测试 Cost", "n_fallback": "退回格数", "gate_test_mean": "门控均值", "n_seeds": "种子数"})), "",
          "## 8. 披露", "",
          "- Tev1-4B（tev1:latest，Q8_0，约 4.3B）本次只发 1 个 8 分类主问；Qwen3.5-4B（qwen3.5:4b，Q4，约 4.7B）。量化精度与模板不同，延迟差异只在“当前实现”意义下成立。",
          "- n = 151 为整个训练池：三个种子抽到的是同一批样本，只有行序不同（行序会影响内部交叉验证的分折），因此 n = 151 只报告 1 个种子（seed = %d），不把重复的训练集当作独立种子计数；iter16_text_metrics.csv 里 n = 151 的 3 行训练集相同，评估只用 seed = %d 那一行。" % (SEEDS[0], SEEDS[0]),
          "- Qwen JSON 概率（zsp）的解析失败样本不进入任何指标（与 D5 口径一致）；Qwen 硬标签（zsf）以 one-hot 概率进入 Bayes 决策，无法做代价重加权。",
          "- 完整性口径：每条样本都已推理即视为跑完；某模型有效记录低于 80% 时整体按 PARTIAL 处理。训练池中无有效概率的行不参与轻量头拟合（detail 表 n_train_used）。",
          "- 训练池仅 151 条、测试 200 条，且按年 OOT（训练 2015–2021 → 测试 2022–2023）；去词干子集更小，不显著的结果不应解读为等价。", ""]
    open(os.path.join(DIR, "iter16_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


# ------------------------------------------------------------------ self-check（合成数据，不读任何推理产物）
def selfcheck():
    rng = np.random.default_rng(0)
    Cn = c.cn(5)
    assert i12.K == K == len(SHORT) and not SP_T2B["c4"] and not SP_VS["gate"] and SP_VS["bias"] and SP_T2B["gate"]
    n, nt = 60, 40
    A = rng.dirichlet(np.ones(K) * 0.5, n + nt)
    y = np.concatenate([rng.integers(0, 5, n - 3), [5, 6, 7]])
    X = rng.normal(size=(n + nt, 6))
    res, info = fit_cell(A, np.arange(n), np.arange(n, n + nt), y, X[:n], X[:n], X[n:], Cn)
    assert set(res) == {VS, VSREG, STK, T2B, T3, TEXT} and info["folds"] == 3
    for P, ex in res.values():
        assert P.shape == (nt, K) and np.allclose(P.sum(1), 1.0) and np.isfinite(P).all()
    for meth in (VS, TEXT, STK, VSREG, T2B, T3):              # 头的参数个数：VS 9、堆叠 2、TF-IDF 0、VS_reg 9、T2b / T2b+T3 13
        assert res[meth][1]["n_params"] == {VS: 1 + K, TEXT: 0, STK: 2, VSREG: 1 + K, T2B: 1 + K + 4, T3: 1 + K + 4}[meth], meth
    assert res[VSREG][1]["n_params"] == 1 + K and res[T2B][1]["n_params"] == 1 + K + 4 and res[T3][1]["n_params"] == 1 + K + 4
    # 零正则偏置头 = 既有 VectorScaling
    v = {"p": A[:n], "c": np.full((n, 5), 0.5), "y": y}
    v["lp"] = np.log(np.clip(v["p"], EPS, None))
    pr = i12.predict_head(i12.fit_head(v, {"spec": SP_VS, "mu": 0.0, "lam": 0.0, "beta": 0.0, "Cn": Cn}), v)[0]
    T, b = m._fit_scale(v["lp"], y, vector=True)
    assert np.abs(pr - m._softmax(v["lp"] / T + b)).max() < 2e-3
    # 对齐：交集行号与各自下标
    cm, ja, jb = common(np.array([0, 2, 5, 7]), np.array([1, 2, 5, 9]))
    assert cm.tolist() == [2, 5] and ja.tolist() == [1, 2] and jb.tolist() == [1, 2]
    # 路由：打分方向、固定比例、OOT 阈值使训练折外路由率 ≈ 预算
    P = rng.dirichlet(np.ones(K), 300)
    sc = route_scores(P, Cn)
    assert np.allclose(sc["bayes_min_risk"], (P @ Cn).min(1)) and (sc["1-max_p"] >= 0).all()
    for r in FRACS:
        assert abs(route_top_frac(sc["entropy"], r).mean() - r) < 1e-12
    s = rng.normal(size=2000)
    assert abs((s[1000:] >= np.quantile(s[:1000], 0.7)).mean() - 0.3) < 0.04
    yy, yh = np.array([0, 1, 3]), np.array([3, 1, 3])
    assert abs(c.dec_metrics(yy, yh, Cn)["threat_miss_rate"] - 0.5) < 1e-12
    pc = pd.DataFrame(perclass_rows("t", yy, yh, Cn))
    assert abs(pc.cost_share.sum() - 1.0) < 1e-12 and pc[pc.y_true == SHORT[3]].threat_miss_rate.isna().all()
    assert abs(pd.DataFrame(confusion_rows("t", yy, yh, Cn)).cost_total.sum() - Cn[yy, yh].sum()) < 1e-12
    # load_llm：族名 → 记录文件；硬标签只有 label 没有 P；解析失败行与“取最新一条”的口径
    global DIR
    import shutil
    import tempfile
    tmp, old = tempfile.mkdtemp(prefix="iter16c_sc_"), DIR
    DIR = tmp
    try:
        fr = pd.concat(c.load_frame())
        sid = fr.sample_id.iloc[[0, 1, 2, c.N_TEST]].tolist()
        with open(os.path.join(tmp, b16.PATH["zsf"]), "w", encoding="utf-8") as f:
            f.write(json.dumps({"sample_id": sid[0], "mode": "zsf", "label": 3}) + "\n")
            f.write(json.dumps({"sample_id": sid[1], "mode": "zsf", "label": -1, "error": "parse_fail"}) + "\n")
            f.write(json.dumps({"sample_id": sid[2], "mode": "zsf", "label": -1, "error": "parse_fail"}) + "\n")
            f.write(json.dumps({"sample_id": sid[2], "mode": "zsf", "label": 1}) + "\n")
        with open(os.path.join(tmp, b16.PATH["zsp"]), "w", encoding="utf-8") as f:
            f.write(json.dumps({"sample_id": sid[0], "mode": "zsp", "parse_ok": False, "P": None}) + "\n")
            f.write(json.dumps({"sample_id": sid[3], "mode": "zsp", "latency_s": 2.0, "parse_ok": True, "P": [1.0] + [0.0] * (K - 1)}) + "\n")
        A, lat, st = load_llm("qzsf")
        assert st["n_test_ok"] == 2 and st["n_pool_ok"] == 0 and st["n_latest_invalid"] == 1 and st["errors"] == ["parse_fail"], st
        assert abs(A[0, 3] - 1.0) < 1e-5 and np.isnan(A[1]).all() and abs(A[2, 1] - 1.0) < 1e-5
        A, lat, st = load_llm("qzsp")
        assert st["n_test_ok"] == 0 and st["n_pool_ok"] == 1 and st["n_latest_invalid"] == 1 and lat[c.N_TEST] == 2.0, st
        assert np.isnan(A[:c.N_TEST]).all()
    finally:
        DIR = old
        shutil.rmtree(tmp, ignore_errors=True)
    print("SELFCHECK_OK", flush=True)


# ------------------------------------------------------------------ end-to-end synthetic run（假推理记录写进临时目录，不碰正式产物、不调用 Ollama）
def synthetic(boot):
    global DIR
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix="iter16c_syn_")
    old, ok = (DIR, c.DIR), False
    DIR = c.DIR = tmp
    try:
        rng = np.random.default_rng(1)
        test, pool = c.load_frame()
        yall = pd.concat([test.y, pool.y]).to_numpy(int)
        for i, (sid, split, yy) in enumerate(zip(pd.concat([test.sample_id, pool.sample_id]), pd.concat([test.split, pool.split]), yall)):
            for fam, n_rows in (("tev1", 351), ("qzslp", 351), ("qzsp", 351), ("qzsf", 200)):
                rm, rec = FILE[fam], {"sample_id": sid, "mode": FILE[fam], "split": split}
                if fam == "qzsp" and i % 17 == 3:                     # JSON 概率留几条解析失败（与真实文件的写法一致）
                    rec.update({"parse_ok": False, "P": None})
                elif fam == "qzsf":                                   # 硬标签记录只有 label、没有 P
                    rec["label"] = int(yy)
                else:
                    logits = rng.normal(size=K)
                    logits[yy] += 2.0 if fam in ("tev1", "qzslp") else 0.8
                    p = np.exp(logits - logits.max())
                    p /= p.sum()
                    rec.update({"latency_s": 10.0 + i % 7, "P": p.tolist()})
                if i >= n_rows:
                    continue
                open(os.path.join(tmp, b16.PATH[rm]), "a", encoding="utf-8").write(json.dumps(rec) + "\n")
        pd.DataFrame([{"key": k, "model": k, "what": "", "params": "", "quant": "", "threads": "", "n_calls": 30,
                       "latency_median_s": v, "latency_p90_s": v * 1.2, "input_tokens_mean": 100.0, "output_tokens_mean": 0.0}
                      for k, v in (("tev1_s1q", 30.0), ("qzslp", 20.0), ("qzsf", 22.0), ("tfidf", 0.006), ("minilm", 0.09))]).to_csv(
            os.path.join(tmp, "iter16_latency.csv"), index=False)
        c.run_text()
        rc = run(boot)
        assert os.path.exists(os.path.join(tmp, "iter16_report.md")) and rc == 0, rc
        t = pd.read_csv(os.path.join(tmp, "iter16_tests.csv"))
        d = pd.read_csv(os.path.join(tmp, "iter16_detail.csv"))
        assert len(t) > 1000 and t[["lo", "hi", "diff"]].notna().all().all() and (t.lo <= t.hi).all()
        tn = t[(t.k == 5) & (t.metric == "cost") & (t.subset == "all")]
        jf, ot = tn[tn.a.str.contains("JSON-probs")], tn[~tn.a.str.contains("JSON-probs") & ~tn.b.str.contains("JSON-probs")]
        bad = pd.concat([jf[jf.n != 188], ot[ot.n != 200]])
        assert not len(bad), "JSON 概率解析失败样本应被排除（JSON 概率族 n=188，其余 n=200）：\n" + bad[["pair", "n", "seed"]].drop_duplicates().to_string()
        jl = d[(d.model == "Qwen-4B JSON-probs") & (d.n_train > 0)]
        assert jl.n_train_used.notna().all() and (jl.n_train_used <= jl.n_train).all() and jl.cost.notna().all()
        assert d[d.n_train == 0].n_train_used.isna().all()
        with np.load(os.path.join(tmp, "iter16_probs.npz")) as z:
            assert z["P"].shape[1] == K and np.allclose(z["P"].sum(1), 1.0)
        a = d[d.n_train == 151]
        assert (a.groupby(["model", "method"]).seed.nunique() == 1).all() and set(a.seed) == {SEEDS[0]}, "n=151 只应有 1 个种子"
        assert (d[(d.n_train > 0) & (d.n_train < 151)].groupby(["model", "method"]).seed.nunique() == len(SEEDS)).all()
        o = pd.read_csv(os.path.join(tmp, "iter16_h1_oot.csv"))
        assert set(o.k) == set(KS) and o.route_rate.between(0, 1).all() and len(pd.read_csv(os.path.join(tmp, "iter16_h1_pareto.csv"))) > 0
        print(f"SYNTHETIC_OK tests={len(t)} detail={len(d)} h1_oot={len(o)}（{t.pair.nunique()} 组对比）", flush=True)
        ok = True
    finally:
        DIR, c.DIR = old
        if ok:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"自检未通过：产物保留在 {tmp}", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="用假推理记录在临时目录走完整评估流程（自检用）")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if a.selfcheck:
        selfcheck()
        rc = 0
    elif a.synthetic:
        rc = synthetic(200)
    else:
        rc = run(a.boot)
    print(f"EXIT={rc}", flush=True)
