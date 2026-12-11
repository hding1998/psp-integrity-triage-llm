# -*- coding: utf-8 -*-
"""投稿稿回填用的离线补算：只读已落盘概率，不新增任何推理，不启动 Ollama 请求。

1. H1 路由（TF-IDF+LR n=100 → Tev1-4B 零样本 / Tev1-4B+T2b）在 k=5 下的去词干子集（no_stem, N=218）指标，
   全量集（N=301）同格重算并与 iter13_h1_plus_t2b.csv 冻结值逐值核对（容差 1e-9）。路由阈值与打分沿用 iter13 的同一代码路径。
2. Qwen 原生 logprobs + 普通 VectorScaling（n=100）的 k 扫描与对称配对检验：B0 的倍率敏感性对 qzslp 只登记了 VS_reg，
   这里补齐普通 VS 行，供正文表 2 / 补充材料与 Tev1-4B+VS 对称引用。
3. 由 iter13_cost_reversals.csv 生成补充材料用的逐配对方向状态表（Markdown）。

用法：OMP_NUM_THREADS=1 python exp_iter19_paper_backfill.py
输出：runs/pilot_phmsa/iter19_router_no_stem.csv、iter19_qzslp_vs_ksweep.csv、iter19_qzslp_vs_tests.csv、
      manuscript/psp_submission/table_S5_reversals.md
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import re  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_iter13_audit_bundle as a13  # noqa: E402

BOOT = 2000
SUB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manuscript", "psp_submission")
K = a13.K


def router_no_stem(B):
    rows = []
    slow = {"Tev1-4B zs": (lambda s: B.get(a13.S("zs4b", "zs", 0), s), 0),
            "Tev1-4B+T2b": (lambda s: B.get(a13.S("zs4b", "T2b", 100), s), 100)}
    for name, (ps, n_slow) in slow.items():
        for seed in a13.m.SEEDS:
            fast = a13.h1_fast(100, seed)
            P_slow = ps(seed)
            Cn = a13.CN(5)
            for b in a13.BUDGETS:
                s_oof, s_te = (fast["oof"] @ Cn).min(1), (fast["P_fast"] @ Cn).min(1)
                tau = float(np.quantile(s_oof, 1.0 - b))
                rt = s_te >= tau
                P_mix = np.where(rt[:, None], P_slow, fast["P_fast"])
                rec = {"slow": name, "seed": seed, "budget": b, "tau": tau, "route_rate": float(rt.mean())}
                for sub, msk in a13.SUBSETS.items():
                    pm = a13.point_metrics(a13.YTE[msk], P_mix[msk], Cn)
                    rec.update({f"{k}_{sub}": v for k, v in pm.items()})
                    rec[f"n_routed_{sub}"] = int(rt[msk].sum())
                    rec[f"n_{sub}"] = int(msk.sum())
                rec["avg_latency_s"] = fast["t_fast"] + rec["route_rate"] * a13.T_SLOW
                rows.append(rec)
    df = pd.DataFrame(rows)
    frozen = pd.read_csv(os.path.join(a13.OUT, "iter13_h1_plus_t2b.csv"))
    worst = 0.0
    for _, r in df.iterrows():
        f = frozen[(frozen.slow == r.slow) & (frozen.seed == r.seed) & (np.isclose(frozen.budget, r.budget))]
        assert len(f) == 1, (r.slow, r.seed, r.budget)
        for a, b_ in (("cost_all", "cost"), ("acc_bayes_all", "acc_bayes"), ("macro_f1_bayes_all", "macro_f1_bayes"),
                      ("threat_miss_rate_all", "threat_miss_rate"), ("nll_all", "nll"), ("brier_all", "brier"), ("route_rate", "route_rate")):
            worst = max(worst, abs(float(r[a]) - float(f[b_].iloc[0])))
    print(f"[iter19] 路由全量集冻结核对通过，最大绝对偏差 = {worst:.2e}（容差 1e-9）", flush=True)
    assert worst < 1e-9, worst
    return df


def router_no_stem_tests(df):
    """去词干子集上：路由 vs 全慢、路由 vs 全快（逐种子配对自助，B=2000）。"""
    Cn = a13.CN(5)
    msk = a13.SUBSETS["no_stem"]
    y = a13.YTE[msk]
    out = []
    for name in ("Tev1-4B zs", "Tev1-4B+T2b"):
        for seed in a13.m.SEEDS:
            fast = a13.h1_fast(100, seed)
            P_slow = a13.B_.get(a13.S("zs4b", "zs" if name == "Tev1-4B zs" else "T2b", 0 if name == "Tev1-4B zs" else 100), seed)
            for b in a13.BUDGETS:
                s_oof, s_te = (fast["oof"] @ Cn).min(1), (fast["P_fast"] @ Cn).min(1)
                tau = float(np.quantile(s_oof, 1.0 - b))
                rt = s_te >= tau
                P_mix = np.where(rt[:, None], P_slow, fast["P_fast"])[msk]
                yh = np.argmin(P_mix @ Cn, 1)
                for tag, Pbase in (("vs_all_slow", P_slow[msk]), ("vs_all_fast", fast["P_fast"][msk])):
                    for met, (d, lo, hi) in a13.boot_paired(y, P_mix, Pbase, Cn, BOOT, ya=yh).items():
                        out.append({"slow": name, "seed": seed, "budget": b, "subset": "no_stem", "test": tag, "metric": met,
                                    "diff": d, "lo": lo, "hi": hi, "sig_a_better": a13.flags(met, lo, hi)[0],
                                    "sig_a_worse": a13.flags(met, lo, hi)[1]})
    return pd.DataFrame(out)


def qzslp_plain_vs(B):
    ks = a13.KS
    rows, tests = [], []
    for k in ks:
        Cn = a13.CN(k)
        for seed in a13.m.SEEDS:
            Pa = B.get(a13.S("zs4b", "Tev1 + VectorScaling", 100), seed)
            Pb = B.get(a13.S("qzslp", "Tev1 + VectorScaling", 100), seed)
            Pc = B.get(a13.S("qzslp", "VS_reg", 100), seed)
            assert Pa is not None and Pb is not None and Pc is not None
            for nm, P in (("Qwen-4B zslp+VS (n=100)", Pb), ("Qwen-4B zslp+VS_reg (n=100)", Pc), ("Tev1-4B+VS (n=100)", Pa)):
                for sub, msk in a13.SUBSETS.items():
                    rows.append({"k": k, "seed": seed, "model": nm, "subset": sub, **a13.point_metrics(a13.YTE[msk], P[msk], Cn)})
            for sub, msk in a13.SUBSETS.items():
                for met, (d, lo, hi) in a13.boot_paired(a13.YTE[msk], Pa[msk], Pb[msk], Cn, BOOT).items():
                    tests.append({"k": k, "seed": seed, "subset": sub, "metric": met, "diff": d, "lo": lo, "hi": hi,
                                  "sig_a_better": a13.flags(met, lo, hi)[0], "sig_a_worse": a13.flags(met, lo, hi)[1]})
    return pd.DataFrame(rows), pd.DataFrame(tests)


SYM = {"a_better": "A+", "a_worse": "A−", "ns_or_mixed": "ns"}


def reversal_markdown():
    r = pd.read_csv(os.path.join(a13.OUT, "iter13_cost_reversals.csv"))
    ks = sorted({int(x) for s in r.status_by_k for x in re.findall(r"k=(\d+):", s)})
    lines = ["*Table S5: Direction status of the 65 pre-registered system pairs (full test set, $N = 301$) at each threat-miss multiplier $k$. "
             "For each metric, a pair is marked A+ (A significantly better than B on all seeds), A− (significantly worse on all seeds), or ns "
             "(95% paired bootstrap interval includes zero on at least one seed). A reversal would require A+ at one $k$ and A− at another $k$; "
             "none occurred, on either the full set or the stem-removed subset ($N = 218$, 61 pairs).*", ""]
    def short(p):
        for a, b in (("H1 TF-IDF(n=100)→Tev1-4B zs ", "Router→Tev1-4B, target "), ("H1 TF-IDF(n=100)→", "Router→"),
                     ("全快 TF-IDF+LR (n=100)", "All-fast TF-IDF (n=100)"), ("全慢 ", "All-slow "),
                     ("Tev1-4B+Tev1 + VectorScaling", "Tev1-4B + VS"), ("Qwen-4B zslp+Tev1 + VectorScaling", "Qwen-logprobs + VS"),
                     ("Qwen-4B zslp zs", "Qwen-logprobs zero-shot"), ("Qwen-4B zslp+T2b + T3", "Qwen-logprobs + gating + cost"), ("Qwen-4B zslp+T2b", "Qwen-logprobs + gating"),
                     ("Qwen-4B zslp+VS_reg", "Qwen-logprobs + reg. VS"), ("Tev1-4B+T2b + T3", "Tev1-4B + gating + cost"),
                     ("Tev1-4B+T2b", "Tev1-4B + gating"), ("Tev1-4B+VS_reg", "Tev1-4B + reg. VS"), ("Tev1-0.8B+VS_reg", "Tev1-0.8B + reg. VS"),
                     ("Qwen-4B zslp zs", "Qwen-logprobs zero-shot"), ("Qwen-4B zslp", "Qwen-logprobs"), ("Qwen-4B zsp zs", "Qwen-JSON zero-shot"),
                     ("Qwen-4B zsp", "Qwen-JSON"), ("Tev1-4B zs", "Tev1-4B zero-shot"), ("Tev1-0.8B zs", "Tev1-0.8B zero-shot"),
                     ("Laya zs", "Laya zero-shot"), ("MiniLM-FT+ft+VS", "MiniLM-FT + VS"), ("MiniLM-FT+ft", "MiniLM-FT, no VS"),
                     ("MiniLM+LR", "MiniLM+LR"), ("rule lexicon", "Rule lexicon"), ("b=", "")):
            p = p.replace(a, b)
        return p

    ab = r.pair.str.split(" vs ", expand=True)
    r["A"], r["B"] = ab[0].map(short), ab[1].map(short)
    assert not r[["A", "B"]].isna().any().any()
    for metric, label in (("cost", "Cost"), ("threat_miss_rate", "Threat miss rate"), ("nll", "NLL"),
                          ("acc_bayes", "Bayes accuracy"), ("macro_f1_bayes", "Bayes macro-F1"), ("brier", "Brier")):
        d = r[(r.metric == metric) & (r.subset == "all")]
        d = d.sort_values(["A", "B"], kind="stable")
        cnt = {s: 0 for s in SYM.values()}
        lines += [f"**{label}**", "", "| System A | System B | " + " | ".join(f"$k = {k}$" for k in ks) + " |",
                  "| :--- | :--- | " + " | ".join([":---:"] * len(ks)) + " |"]
        for _, x in d.iterrows():
            st = re.findall(r"k=\d+:(\w+)", x.status_by_k)
            for s in st:
                cnt[SYM[s]] += 1
            lines.append(f"| {x.A} | {x.B} | " + " | ".join(SYM[s] for s in st) + " |")
        lines += ["", f"Cell totals: A+ {cnt['A+']}, A− {cnt['A−']}, ns {cnt['ns']} (65 pairs × {len(ks)} multipliers).", ""]
    d = r[r.subset == "no_stem"]
    cells = [s for s_ in d.status_by_k for s in re.findall(r"k=\d+:(\w+)", s_)]
    tot = {v: sum(SYM[s] == v for s in cells) for v in SYM.values()}
    lines += [f"Stem-removed subset totals over all six metrics: A+ {tot['A+']}, A− {tot['A−']}, ns {tot['ns']} "
              f"(61 pairs × {len(ks)} multipliers × 6 metrics = {len(cells)} cells).", ""]
    return "\n".join(lines), r


def main():
    warnings.filterwarnings("ignore")
    if len(sys.argv) > 1 and sys.argv[1] == "md":      # 仅重建 Table S6（不加载概率文件）
        md, r = reversal_markdown()
        with open(os.path.join(SUB, "table_S5_reversals.md"), "w", encoding="utf-8") as f:
            f.write(md)
        print("ITER19_MD_DONE", flush=True)
        return
    a13.init_latency()
    B = a13.Bundle()
    a13.B_ = B
    df = router_no_stem(B)
    df.to_csv(os.path.join(a13.OUT, "iter19_router_no_stem.csv"), index=False)
    cols = ["route_rate", "avg_latency_s", "cost_all", "threat_miss_rate_all", "acc_bayes_all", "macro_f1_bayes_all", "nll_all", "brier_all",
            "cost_no_stem", "threat_miss_rate_no_stem", "acc_bayes_no_stem", "macro_f1_bayes_no_stem", "nll_no_stem", "brier_no_stem"]
    agg = df.groupby(["slow", "budget"])[cols].agg(["mean", "min", "max"]).round(4)
    print(agg.T.to_string(), flush=True)
    te = router_no_stem_tests(df)
    te.to_csv(os.path.join(a13.OUT, "iter19_router_no_stem_tests.csv"), index=False)
    print(te[(te.metric == "cost")].round(4).to_string(), flush=True)
    sc, st = qzslp_plain_vs(B)
    sc.to_csv(os.path.join(a13.OUT, "iter19_qzslp_vs_ksweep.csv"), index=False)
    st.to_csv(os.path.join(a13.OUT, "iter19_qzslp_vs_tests.csv"), index=False)
    print(sc.groupby(["model", "subset", "k"])[["cost", "acc_bayes", "macro_f1_bayes", "threat_miss_rate"]].mean().round(4).unstack("k").to_string(), flush=True)
    print(st.groupby(["subset", "k", "metric"])[["sig_a_better", "sig_a_worse"]].sum().unstack("metric").to_string(), flush=True)
    md, r = reversal_markdown()
    with open(os.path.join(SUB, "table_S5_reversals.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(r.groupby(["subset", "metric"])["reversal"].agg(["size", "sum"]).to_string(), flush=True)
    print("ITER19_DONE", flush=True)


if __name__ == "__main__":
    main()
