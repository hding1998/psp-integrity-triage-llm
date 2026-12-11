# -*- coding: utf-8 -*-
"""Task 1（迭代实验 12b）：Tev1-4B 全量测试集零样本 5 模型终局对决 + H1 风险感知快慢级联路由头。
规格见 实验协议 第三节 Task 1 与第四节模块 H1，以及项目组的裁决口径。

A. 零样本对决：Tev1-4B / Qwen3.5-4B (zsp, zsf, fsf) / Tev1-0.8B，在共同测试集上输出 7 指标
   （Cost / Acc_b / F1_b / Acc_a / Brier / NLL / ECE），对全部模型两两做配对自助（B=2000）95% 区间，
   覆盖 Cost / Macro-F1 / Acc_b / Brier / NLL；另出逐类混淆与代价拆解、218 条去词干困难子集结果。
B. H1 级联：(a) Fast = TF-IDF+LR（n ∈ {25, 50, 100}）→ Slow = Tev1-4B；
            (b) Fast = Tev1-0.8B（零样本，或训练子集上拟合的 VectorScaling）→ Slow = Tev1-4B。
   路由打分 s(x)（高分送慢模型）：1-max_p、归一化熵、bayes_min_risk = min_a (p_fast·C_n)_a。
   可选变体 bayes_min_risk + p_fast(威胁组) 仅在 --extra-scorer 时运行。
   * Pareto 扫描（描述性）：按测试集得分分位把固定比例 r 的样本送慢模型——只画曲线，不是可部署阈值。
   * 严格 OOT 阈值（可部署）：τ 只在训练子集（pool 内 n 条）的折外快模型概率上按预算 b ∈ {30%, 50%} 选定，
     固定后用到测试集，汇报真实路由率、平均延迟、延迟降幅、代价、宏 F1、威胁漏报率，
     以及相对“全快 / 全慢”的配对自助区间。

防泄露：训练子集 = p11._sub(pool, n, seed)；TF-IDF+LR 超参由训练子集内 3 折 NLL 选定（与 p11.fit_lr 同一网格），
折外预测沿用同一超参；VectorScaling 只在训练子集上拟合；折外快模型概率由训练子集内部 3 折产生；
测试集只用于最终汇报。既有断点与产物一律只读。

延迟口径：Tev1-0.8B / Tev1-4B 取各自 jsonl 中测试集样本的 latency_s 中位数（4B 是在 0.8B 推理与离线脚本并行、
纯 CPU 的机器负载下测得，偏保守）；TF-IDF+LR 为本机批量预测实测均摊。平均延迟 = t_fast + r·t_slow。
量化与模板差异（tev1:latest 8-bit ~4.3B，1 主问 + 5 概念问；qwen3.5:4b 4-bit ~4.7B，单问）意味着
绝对延迟不可直接比较，表中一并列出仅作参考。Qwen-fsf 的少样本示例取自训练池，不是严格的零标注口径。

用法：
  python exp_iter12b_cascade_head.py showdown [--allow-partial] [--boot 2000] [--tag test301]
  python exp_iter12b_cascade_head.py cascade [--sizes 25,50,100] [--boot 2000] [--tag zs4b] [--extra-scorer]
  python exp_iter12b_cascade_head.py selfcheck
产出：runs/pilot_phmsa/iter12b_showdown[_tests|_perclass|_confusion]_{tag}.csv、iter12b_h1_{pareto,oot,routes}_{tag}.csv
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import itertools  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exp_iter11_phmsa_pilot as m  # noqa: E402
import exp_iter12_head_tail as i12  # noqa: E402

K = m.K
OUT = m.OUT
MODELS = {"zs4b": "Tev1-4B zs", "qzsp": "Qwen-4B zsp", "qzsf": "Qwen-4B zsf", "qfsf": "Qwen-4B fsf", "zs": "Tev1-0.8B zs"}
FAST = {"tfidf": "Fast=TF-IDF+LR", "zs08_raw": "Fast=Tev1-0.8B zs", "zs08_vs": "Fast=Tev1-0.8B+VectorScaling"}
BASE_SCORERS = ("1-max_p", "entropy", "bayes_min_risk")
EXTRA_SCORER = "bayes_min_risk+threat_prob"          # 交接文档的可选变体，默认不跑（--extra-scorer 开启）
SCORERS = BASE_SCORERS
THREAT = np.array([k in m.INTEGRITY for k in range(K)])
FRACS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
BUDGETS = (0.3, 0.5)
TEST_METRICS = ("cost", "acc_bayes", "macro_f1_bayes", "nll", "brier")
CN = m.cost_matrix() / m.cost_matrix().max()


# ------------------------------------------------------------------ helpers
def load_test(variants, allow_partial):
    """→ (共同测试集 sample_id, {variant: 概率矩阵}, {variant: 延迟}, y, {variant: 测试集有效条数})。"""
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    test = frame[frame.split == "test"]
    need = list(test.sample_id)
    pos = {s: i for i, s in enumerate(need)}
    probs, lat, have = {}, {}, {}
    for v in variants:
        d, P, _ = m.load_s1(v)
        mk = (d.split == "test").to_numpy()
        t, Pt = d[mk], P[mk]                                  # 概率矩阵与 DataFrame 行一一对应，必须用同一掩码
        have[v] = int(len(t))
        pr, lt = np.full((len(need), K), np.nan), np.full(len(need), np.nan)
        for sid, p, l in zip(t.sample_id, Pt, t.latency_s.to_numpy(float)):
            pr[pos[sid]], lt[pos[sid]] = p, l
        probs[v], lat[v] = pr, lt
    valid = np.ones(len(need), bool)
    for v in variants:
        valid &= ~np.isnan(probs[v]).any(1)
    if not allow_partial:
        miss = {v: int((~np.isnan(probs[v]).any(1)).sum()) for v in variants}
        assert all(x == len(need) for x in miss.values()), f"测试集未齐: {miss} / {len(need)}（冒烟可加 --allow-partial）"
    y = test.y.to_numpy(int)[valid]
    return np.array(need)[valid], {v: probs[v][valid] for v in variants}, {v: lat[v][valid] for v in variants}, y, have


def boot_decisions(y, ya, yb, boot, seed=42):
    """决策级配对自助：a − b 的代价/准确率区间（负数 = a 更好），宏 F1 区间（正数 = a 更好）。"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (boot, len(y)))
    per = {"cost": CN[y, ya] - CN[y, yb], "acc_bayes": (yb == y).astype(float) - (ya == y).astype(float)}
    out = {k: (float(v.mean()), float(np.quantile(v[idx].mean(1), 0.025)), float(np.quantile(v[idx].mean(1), 0.975)))
           for k, v in per.items()}
    f = np.array([i12._macro_f1_boot(y[i], ya[i]) - i12._macro_f1_boot(y[i], yb[i]) for i in idx])
    out["macro_f1_bayes"] = (float(f.mean()), float(np.quantile(f, 0.025)), float(np.quantile(f, 0.975)))
    return out


def route_scores(P):
    """高分 = 更应送慢模型。全部基于快模型自己的概率。"""
    Pc = np.clip(P, 1e-9, None)
    ent = -(Pc * np.log(Pc)).sum(1) / np.log(K)
    risk = (P @ CN).min(1)
    return {"1-max_p": 1.0 - P.max(1), "entropy": ent, "bayes_min_risk": risk,
            "bayes_min_risk+threat_prob": risk + P[:, THREAT].sum(1)}


def cascade_decisions(P_fast, P_slow, routed):
    """路由处取慢模型的 Bayes 动作，其余取快模型。"""
    ya = np.argmin(P_fast @ CN, 1)
    yb = np.argmin(P_slow @ CN, 1)
    return np.where(routed, yb, ya), ya, yb


def route_top_frac(s, r):
    """按得分把固定比例 r 的样本送慢模型（并列时按原顺序，仅作描述性扫描）。"""
    k = int(round(r * len(s)))
    out = np.zeros(len(s), bool)
    if k > 0:
        out[np.argsort(-s, kind="stable")[:k]] = True
    return out


def threat_miss(y, yh):
    """真实为威胁类 {EXC, CORR, MAT} 而被判为非威胁类的比例。"""
    hit = THREAT[y]
    return float(((~THREAT[yh]) & hit).sum() / hit.sum()) if hit.any() else np.nan


def row_metrics(y, yh, routed, t_fast, t_slow):
    r = float(routed.mean())
    avg = t_fast + r * t_slow
    return {"cost": float(CN[y, yh].mean()), "acc_bayes": float((yh == y).mean()), "macro_f1_bayes": i12._macro_f1_boot(y, yh),
            "threat_miss_rate": threat_miss(y, yh), "route_rate": r, "avg_latency_s": avg,
            "latency_reduction_pct": 100.0 * (1.0 - avg / t_slow), "n_routed": int(routed.sum())}


def select_hp(X, y):
    """与 p11.fit_lr(hp=None) 完全相同的内部 3 折 NLL 网格选择，但把选中的超参返回以便折外复用。"""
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


def perclass_rows(name, y, yh, Cn):
    """逐个真实类别：样本数、召回、被判为威胁类的比例、威胁类漏报率、平均代价、占总代价份额、最主要混淆去向。"""
    tot = float(Cn[y, yh].sum())
    out = []
    for k in range(K):
        mk = y == k
        if not mk.any():
            continue
        cnt = np.bincount(yh[mk], minlength=K)
        wrong = np.where(np.arange(K) == k, -1, cnt)
        top = int(np.argmax(wrong))
        cost_k = Cn[y[mk], yh[mk]]
        out.append({"model": name, "y_true": m.SHORT[k], "n": int(mk.sum()),
                    "recall_bayes": float((yh[mk] == k).mean()), "pred_threat_rate": float(THREAT[yh[mk]].mean()),
                    "threat_miss_rate": float((~THREAT[yh[mk]]).mean()) if THREAT[k] else np.nan,
                    "cost_mean": float(cost_k.mean()), "cost_share": float(cost_k.sum() / tot),
                    "top_confusion": m.SHORT[top] if cnt[top] > 0 else "", "top_confusion_n": int(max(cnt[top], 0))})
    return out


def confusion_rows(name, y, yh, Cn):
    """Bayes 决策混淆矩阵的长表（只存非零格），带单位代价与该格合计代价。"""
    out = []
    for k in range(K):
        for j in range(K):
            c = int(((y == k) & (yh == j)).sum())
            if c:
                out.append({"model": name, "y_true": m.SHORT[k], "y_pred": m.SHORT[j], "count": c,
                            "unit_cost": float(Cn[k, j]), "cost_total": float(Cn[k, j] * c)})
    return out


# ------------------------------------------------------------------ A. zero-shot showdown
def showdown(boot, tag, allow_partial):
    ids, probs, lat, y, have = load_test(list(MODELS), allow_partial)
    n = len(y)
    print(f"[iter12b|showdown] 共同样本 n={n} | 各模型测试集有效条数 {have}", flush=True)
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str}).set_index("sample_id")
    text = frame.loc[ids].state.to_numpy()
    lex = m.RULES["rule classname"]
    stem = np.array([str(t).lower().count(lex[int(yy)][0]) > 0 for t, yy in zip(text, y)])
    C = m.cost_matrix()
    rows, tests, pcls, confs = [], [], [], []
    for v, name in MODELS.items():
        mt = i12.all_metrics(y, probs[v], C)
        l = lat[v][~np.isnan(lat[v])]
        yh = np.argmin(probs[v] @ CN, 1)
        pcls += perclass_rows(name, y, yh, CN)
        confs += confusion_rows(name, y, yh, CN)
        row = {"model": name, "variant": v, "n_test": n, "max_prob_mean": float(probs[v].max(1).mean()),
               "latency_median_s": float(np.median(l)) if len(l) else np.nan,
               "latency_mean_s": float(l.mean()) if len(l) else np.nan, **mt}
        for nm, msk in (("no_stem", ~stem), ("stem", stem)):
            row.update({f"{k}_{nm}": val for k, val in i12.all_metrics(y[msk], probs[v][msk], C).items()
                        if k in ("cost", "acc_bayes", "macro_f1_bayes", "acc_argmax", "nll", "brier")})
        rows.append(row)
        print(f"  {name:14s} cost={mt['cost']:.4f} acc_b={mt['acc_bayes']:.4f} f1_b={mt['macro_f1_bayes']:.4f} "
              f"acc_a={mt['acc_argmax']:.4f} f1_a={mt['macro_f1_argmax']:.4f} brier={mt['brier']:.4f} nll={mt['nll']:.4f} "
              f"lat_med={row['latency_median_s']:.1f}s no_stem_cost={row['cost_no_stem']:.4f}", flush=True)
    for a, b in itertools.combinations(MODELS, 2):
        res = dict(i12.paired_boot(y, probs[a], probs[b], CN, boot))       # 键：cost / nll / brier / macro_f1
        res["macro_f1_bayes"] = res.pop("macro_f1")
        res["acc_bayes"] = boot_decisions(y, np.argmin(probs[a] @ CN, 1), np.argmin(probs[b] @ CN, 1), boot)["acc_bayes"]
        for met in TEST_METRICS:
            d, lo, hi = res[met]
            pos = met == "macro_f1_bayes"
            tests.append({"model_a": MODELS[a], "model_b": MODELS[b], "metric": met, "diff": d, "lo": lo, "hi": hi,
                          "sig_better": bool(lo > 0 if pos else hi < 0), "sig_worse": bool(hi < 0 if pos else lo > 0)})
    sd, td = pd.DataFrame(rows), pd.DataFrame(tests)
    pc, cf = pd.DataFrame(pcls), pd.DataFrame(confs)
    sd.to_csv(os.path.join(OUT, f"iter12b_showdown_{tag}.csv"), index=False)
    td.to_csv(os.path.join(OUT, f"iter12b_showdown_tests_{tag}.csv"), index=False)
    pc.to_csv(os.path.join(OUT, f"iter12b_showdown_perclass_{tag}.csv"), index=False)
    cf.to_csv(os.path.join(OUT, f"iter12b_showdown_confusion_{tag}.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\n[iter12b|showdown] 配对自助（a − b：代价/NLL/Brier 负数 = a 更好；宏 F1 正数 = a 更好）", flush=True)
    print(td.assign(ci=td.apply(lambda r: f"[{r.lo:+.4f}, {r.hi:+.4f}]", axis=1)).drop(columns=["lo", "hi"]).round(4)
          .to_string(index=False), flush=True)
    print("\n[iter12b|showdown] 逐类拆解（Bayes 决策；pred_threat_rate = 该类被判为威胁类的比例）", flush=True)
    print(pc.round(4).to_string(index=False), flush=True)
    print("\n[披露] Tev1-4B（tev1:latest，8-bit，~4.3B，1 主问 + 5 概念问）与 Qwen3.5-4B（qwen3.5:4b，4-bit，~4.7B，单问）\n"
          "       量化与模板不同，绝对延迟不可直接比较；Tev1-4B 延迟在 CPU 并行负载下测得，偏保守。\n"
          "       Qwen-fsf 的少样本示例取自训练池，不属于严格的零标注口径。", flush=True)
    print("SHOWDOWN_DONE", flush=True)


# ------------------------------------------------------------------ B. H1 cascade
def cascade(sizes, boot, tag, allow_partial):
    ids, probs, lat, y, have = load_test(["zs4b", "zs"], allow_partial)
    n_te = len(y)
    print(f"[iter12b|h1] 共同样本 n={n_te} | 测试集有效条数 {have}", flush=True)
    P_slow = probs["zs4b"]
    t_slow = float(np.nanmedian(lat["zs4b"]))
    t_08 = float(np.nanmedian(lat["zs"]))
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    pool = frame[frame.split == "pool"].reset_index(drop=True)
    test = frame[frame.split == "test"].reset_index(drop=True)
    tpos = {s: i for i, s in enumerate(test.sample_id)}
    tj = np.array([tpos[s] for s in ids])
    Xp, Xt = m._load_text_features("tfidf")
    Xte = Xt[tj]
    d08, P08, _ = m.load_s1("zs")
    pos08 = {s: i for i, s in enumerate(d08.sample_id)}
    lp_all = np.log(np.clip(P08, 1e-6, None))
    max_n = max(m.TRAIN_SIZES)
    pareto, oot, routes = [], [], []

    def add_pareto(fk, sk, n, seed, P_fast, t_fast):
        sc = route_scores(P_fast)[sk]
        for r in FRACS:
            rt = route_top_frac(sc, r)
            yh, _, _ = cascade_decisions(P_fast, P_slow, rt)
            pareto.append({"fast": FAST[fk], "scorer": sk, "n_train": n, "seed": seed, "route_frac": r,
                           **row_metrics(y, yh, rt, t_fast, t_slow)})

    def add_oot(fk, sk, n, seed, oof, P_fast, t_fast):
        """τ 只在训练子集折外得分上按预算选定；固定后用于测试集。"""
        s_oof = route_scores(oof)[sk]
        s_te = route_scores(P_fast)[sk]
        for b in BUDGETS:
            tau = float(np.quantile(s_oof, 1.0 - b))
            rt = s_te >= tau
            yh, ya, yb = cascade_decisions(P_fast, P_slow, rt)
            rec = {"fast": FAST[fk], "scorer": sk, "n_train": n, "seed": seed, "budget": b, "tau": tau,
                   "n_oof": int(len(s_oof)), "oof_route_rate": float((s_oof >= tau).mean()),
                   "cost_all_fast": float(CN[y, ya].mean()), "cost_all_slow": float(CN[y, yb].mean()),
                   **row_metrics(y, yh, rt, t_fast, t_slow)}
            for nm, ybase in (("vs_all_fast", ya), ("vs_all_slow", yb)):
                for met, (d, lo, hi) in boot_decisions(y, yh, ybase, boot).items():
                    rec.update({f"{met}_{nm}_diff": d, f"{met}_{nm}_lo": lo, f"{met}_{nm}_hi": hi})
            oot.append(rec)
            for sid, yy, s_ in zip(ids[rt], y[rt], s_te[rt]):
                routes.append({"fast": FAST[fk], "scorer": sk, "n_train": n, "seed": seed, "budget": b, "tau": tau,
                               "sample_id": sid, "y": yy, "score": s_})
            print(f"[iter12b|h1|oot] {fk:9s} {sk:28s} n={n:3d} seed={seed:4d} b={b:.0%}: 路由 {rt.mean():.1%} "
                  f"cost={rec['cost']:.4f} (全快 {rec['cost_all_fast']:.4f} / 全慢 {rec['cost_all_slow']:.4f}) "
                  f"vs全慢 {rec['cost_vs_all_slow_diff']:+.4f} [{rec['cost_vs_all_slow_lo']:+.4f}, {rec['cost_vs_all_slow_hi']:+.4f}] "
                  f"威胁漏报 {rec['threat_miss_rate']:.3f}", flush=True)

    # (1) 快模型 = Tev1-0.8B 零样本：不依赖训练子集，只跑一次
    P_raw = probs["zs"]
    for sk in SCORERS:
        add_pareto("zs08_raw", sk, 0, 0, P_raw, t_08)
    # (2) 依赖训练子集的快模型
    for n in sizes:
        for seed in (m.SEEDS if n < max_n else m.SEEDS[:1]):      # n=300 时各种子训练集相同，只跑一次
            sub = m._sub(pool, n, seed)
            tr_ids = list(sub.sample_id)
            if not set(tr_ids) <= set(pos08):
                print(f"[iter12b|h1] n={n} seed={seed}: 0.8B 训练池未就绪，跳过", flush=True)
                continue
            ii = pool.index.get_indexer(sub.index)
            ti = np.array([pos08[s] for s in tr_ids])
            ytr, lp_tr = d08.y.to_numpy(int)[ti], lp_all[ti]

            # TF-IDF+LR：超参在训练子集内 3 折选；折外预测沿用同一超参
            hp = select_hp(Xp[ii], ytr)
            mdl = m.fit_lr(Xp[ii], ytr, hp)
            t0 = time.time()
            P_tf = m.full_probs(mdl.predict_proba(Xte), mdl.classes_)
            t_tf = (time.time() - t0) / Xte.shape[0]
            oof_tf = np.full((len(ytr), K), np.nan)
            for tr, va in m._splits(ytr):
                if len(np.unique(ytr[tr])) < 2:
                    continue
                fm = m.fit_lr(Xp[ii][tr], ytr[tr], hp)
                oof_tf[va] = m.full_probs(fm.predict_proba(Xp[ii][va]), fm.classes_)

            # Tev1-0.8B + VectorScaling：只在训练子集上拟合；折外为折内拟合
            T, b = m._fit_scale(lp_tr, ytr, vector=True)
            P_vs = m._softmax(np.log(np.clip(P_raw, 1e-6, None)) / T + b)
            oof_vs = np.full((len(ytr), K), np.nan)
            for tr, va in m._splits(ytr):
                if len(np.unique(ytr[tr])) < 2:
                    continue
                Tv, bv = m._fit_scale(lp_tr[tr], ytr[tr], vector=True)
                oof_vs[va] = m._softmax(lp_tr[va] / Tv + bv)

            units = (("tfidf", oof_tf, P_tf, t_tf), ("zs08_vs", oof_vs, P_vs, t_08),
                     ("zs08_raw", P08[ti], P_raw, t_08))
            for fk, oof, P_fast, t_fast in units:
                ok = ~np.isnan(oof).any(1)
                for sk in SCORERS:
                    add_pareto(fk, sk, n, seed, P_fast, t_fast)
                    if ok.sum() >= 10:
                        add_oot(fk, sk, n, seed, oof[ok], P_fast, t_fast)
            print(f"[iter12b|h1] n={n} seed={seed} 完成（tfidf hp={hp}, VS T={T:.2f}）", flush=True)
    pd.DataFrame(pareto).to_csv(os.path.join(OUT, f"iter12b_h1_pareto_{tag}.csv"), index=False)
    pd.DataFrame(oot).to_csv(os.path.join(OUT, f"iter12b_h1_oot_{tag}.csv"), index=False)
    pd.DataFrame(routes).to_csv(os.path.join(OUT, f"iter12b_h1_routes_{tag}.csv"), index=False)
    print(f"H1_DONE pareto={len(pareto)} oot={len(oot)} t_slow={t_slow:.1f}s t_08={t_08:.1f}s", flush=True)


# ------------------------------------------------------------------ self-check
def selfcheck():
    rng = np.random.default_rng(0)
    y = np.arange(40) % K
    P = rng.dirichlet(np.ones(K), len(y))
    sc = route_scores(P)
    for v in sc.values():                                   # 取值范围与方向
        assert v.min() >= 0 and v.max() <= 2.0 + 1e-12
    for k, v in route_scores(np.eye(K)[y]).items():         # 确定性概率 → 前三个打分为 0；第四个退化为威胁类指示
        assert np.allclose(v, THREAT[y] if k.endswith("threat_prob") else 0.0, atol=1e-6), k
    assert np.allclose(route_scores(P)["bayes_min_risk"], (P @ CN).min(1))
    for r in FRACS:                                         # 固定比例路由
        assert abs(route_top_frac(sc["entropy"], r).mean() - r) < 1e-12
    assert route_at_tau_ok(sc["entropy"])
    Ps = rng.dirichlet(np.ones(K), len(y))
    rt = route_top_frac(sc["entropy"], 0.4)
    yh, ya, yb = cascade_decisions(P, Ps, rt)               # 路由处取慢、其余取快
    assert (yh[rt] == yb[rt]).all() and (yh[~rt] == ya[~rt]).all()
    assert (ya == np.argmin(P @ CN, 1)).all()
    assert abs(row_metrics(y, yh, rt, 1.0, 10.0)["avg_latency_s"] - (1.0 + rt.mean() * 10.0)) < 1e-12
    for v in boot_decisions(y, ya, ya.copy(), 200).values():   # a = b → 区间退化为 0
        assert max(abs(x) for x in v) < 1e-12
    d = boot_decisions(y, yb, ya, 400)
    assert abs(d["cost"][0] - (CN[y, yb] - CN[y, ya]).mean()) < 1e-12
    assert d["cost"][1] <= d["cost"][2]                        # 百分位区间不保证覆盖点估计，只查上下界有序
    yy, yh2 = np.array([0, 1, 3]), np.array([3, 1, 3])
    assert abs(threat_miss(yy, yh2) - 0.5) < 1e-12
    pc = pd.DataFrame(perclass_rows("t", yy, yh2, CN))
    assert len(pc) == 3 and abs(pc.cost_share.sum() - 1.0) < 1e-12                # 代价份额求和为 1
    r3 = pc[pc.y_true == "EQF"].iloc[0]
    assert r3.n == 1 and r3.recall_bayes == 1.0 and r3.cost_mean == 0.0 and r3.top_confusion == ""
    r0 = pc[pc.y_true == "EXC"].iloc[0]
    assert r0.recall_bayes == 0.0 and r0.threat_miss_rate == 1.0 and r0.top_confusion == "EQF" and r0.cost_mean == 1.0
    cf = pd.DataFrame(confusion_rows("t", yy, yh2, CN))
    assert cf["count"].sum() == 3 and abs(cf.cost_total.sum() - CN[yy, yh2].sum()) < 1e-12
    # 阈值选择：训练集上分位为 b 的阈值使训练集路由率 ≈ b；同一分布的测试集路由率接近 b
    s = rng.normal(size=2000)
    tau = np.quantile(s[:1000], 0.7)
    assert abs((s[1000:] >= tau).mean() - 0.3) < 0.04
    print("SELFCHECK_OK", flush=True)


def route_at_tau_ok(s):
    return (s >= -1.0).all() and not (s >= 2.0).any()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["showdown", "cascade", "selfcheck"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--sizes", default="25,50,100")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--extra-scorer", action="store_true", help="附带运行可选变体 bayes_min_risk + threat_prob")
    a = ap.parse_args()
    if a.extra_scorer:
        SCORERS = BASE_SCORERS + (EXTRA_SCORER,)
    if a.cmd == "selfcheck":
        selfcheck()
    elif a.cmd == "showdown":
        showdown(a.boot, a.tag or "test301", a.allow_partial)
    else:
        cascade([int(x) for x in a.sizes.split(",")], a.boot, a.tag or "zs4b", a.allow_partial)
