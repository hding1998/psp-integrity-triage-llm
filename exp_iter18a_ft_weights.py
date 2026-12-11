# -*- coding: utf-8 -*-
"""Checkpoint 2 裁决 2 配套：重存一份 MiniLM 全参数微调权重，供空闲延迟基准加载（exp_iter18a）。

背景：exp_iter14a 只在 n=300（全池）时落盘 minilm_ft_n300.pt，而 n=300 格因单机 CPU 预算未运行，
所以没有任何微调权重落盘，B2 延迟表的 MiniLM-FT 行一直是 n_calls=0。

做法：按 iter14a_minilm_ft_metrics.csv 里已记录的（n, seed）选定 lr / 轮数，走同一份代码路径
（exp_iter14a.Finetuner.train，固定轮数、无验证）在同一个训练子集上重训一次并落盘 minilm_ft_n<n>.pt。
测试集概率必须与已封存的 iter14a_minilm_ft_probs.npz 对应行一致（容差 --atol），否则终止：说明重训没有复现原模型，
该权重不得用于延迟表。测试集全程只用于这一次一致性核对，不参与任何选择。

用法：
  python exp_iter18a_ft_weights.py [--n 100] [--seed 42] [--threads 6] [--atol 5e-4]
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import exp_iter14a_finetune_minilm as q14a  # noqa: E402

m, OUT = q14a.m, q14a.OUT


def main(n, seed, threads, atol):
    met = pd.read_csv(os.path.join(OUT, "iter14a_minilm_ft_metrics.csv"))
    row = met[(met.method == "minilm-ft") & (met.n_train == n) & (met.seed == seed)]
    if not len(row):
        raise SystemExit(f"[iter18a] 指标表里没有 minilm-ft n={n} seed={seed} 这一格")
    lr, ep = float(row.lr_selected.iloc[0]), int(row.epochs_selected.iloc[0])
    ft = q14a.Finetuner(threads)
    ft.frozen_check()                                  # 同时给出“依赖升级后”自建前向与冻结特征的实际最大偏差
    tr = m._sub(q14a.POOL, n, seed)
    cids, y = ft.ids(tr.state, ("pool", n, seed)), tr.y.to_numpy(int)
    t0 = time.time()
    _, _, _, head = ft.train(cids, y, lr, seed, epochs=ep)
    P = ft.predict(head)
    train_s = time.time() - t0
    with np.load(os.path.join(OUT, "iter14a_minilm_ft_probs.npz")) as z:
        keys = list(zip(z["method"].astype(str), z["n_train"].astype(int), z["seed"].astype(int)))
        i, ids = keys.index(("minilm-ft", n, seed)), z["sample_id"].astype(str)
        Pref = z["P"][i]
    assert list(ids) == list(q14a.TEST.sample_id), "iter14a 概率文件的样本顺序与测试集不一致"
    err = float(np.abs(P - Pref).max())
    cost_new = m.metrics(q14a.YTE, P, m.cost_matrix())["cost"]
    cost_old = float(row.cost.iloc[0])
    print(f"[iter18a] n={n} seed={seed} lr={lr:g} epochs={ep} 训练 {len(y)} 条（{train_s:.0f}s）| "
          f"重训 vs 已封存测试集概率最大绝对差 = {err:.2e}（容差 {atol:.0e}）| cost 重训 {cost_new:.4f} vs 封存 {cost_old:.4f}", flush=True)
    if err > atol or abs(cost_new - cost_old) > 1e-6:
        raise SystemExit("[iter18a] 重训没有复现已封存的微调模型，权重不落盘（延迟表不得使用）")
    path = os.path.join(OUT, f"minilm_ft_n{n}.pt")
    ft.torch.save({"enc": ft.net.state_dict(), "head": head.state_dict(), "lr": lr, "epochs": ep, "n_train": n, "seed": seed}, path)
    info = {"n_train": n, "seed": seed, "lr": lr, "epochs": ep, "n_train_samples": int(len(y)), "train_seconds": train_s,
            "max_abs_prob_diff_vs_sealed": err, "atol": atol, "cost_retrain": float(cost_new), "cost_sealed": cost_old,
            "weights": os.path.basename(path), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(info, open(os.path.join(OUT, "iter18a_ft_weights.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[iter18a] 已落盘 {path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--atol", type=float, default=5e-4)
    a = ap.parse_args()
    main(a.n, a.seed, a.threads, a.atol)
    print("ITER18A_DONE", flush=True)
    print("EXIT=0")
