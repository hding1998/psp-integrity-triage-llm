# -*- coding: utf-8 -*-
"""Stage B1.1（路线 B）：MiniLM 端到端微调基线（exp_iter14a）。规格见 实验协议 Stage B1.1。

动机：既有 MiniLM+LR 只是冻结编码器上的线性探针；这里补上全参数微调 + 线性头的强文本基线，
回答“Tev1 的少样本优势是否只是因为文本基线太弱”。

协议（测试集从不参与任何选择）：
  * 训练子集 = p11._sub(pool, n, seed)，n ∈ {25, 50, 100, 200, 300} × 3 种子（n=300 即全池，各种子训练集相同，只跑 seed 42）；
  * 学习率 lr ∈ {2e-5, 5e-5}（编码器；线性头 1e-3），最多 15 个 epoch；
  * 每个候选 lr 在训练子集内部做 3 折交叉验证（p11._splits，与其余实验同一折分），按折内验证 NLL 早停（耐心 3）；
    以“各种子最优验证 NLL 的均值”选 lr，再以各种子最优 epoch 的均值作为重训轮数，最后在整个训练子集上重训；
  * 另报 OOF 校准版：VectorScaling（温度 + 类偏置）只在上述折外概率上拟合，再用于测试集概率。
输入口径与冻结探针完全相同：叙述前 300 词 → 每 150 词一段 → 每段均值池化后 L2 归一化 → 各段平均
（脚本开头先做冻结核对：不训练时编码测试集必须与 feat_minilm_test.npy 一致，容差 1e-3）。
输出：runs/pilot_phmsa/iter14a_minilm_ft_metrics.csv、iter14a_minilm_ft_probs.npz、minilm_ft_n300.pt（仅供延迟基准）。

用法：
  python exp_iter14a_finetune_minilm.py [--sizes 25,50,100,200,300] [--threads 6] [--check-only]
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exp_iter11_phmsa_pilot as m  # noqa: E402

K, OUT = m.K, m.OUT
LOCAL = os.path.join(OUT, "minilm")
LRS, EPOCHS, PATIENCE, BATCH = (2e-5, 5e-5), 15, 3, 16
HEAD_LR, WD, MAXLEN, CHUNK_WORDS = 1e-3, 0.01, 256, 150
FRAME = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
TEST = FRAME[FRAME.split == "test"].reset_index(drop=True)
POOL = FRAME[FRAME.split == "pool"].reset_index(drop=True)
YTE = TEST.y.to_numpy(int)


def chunks(text):
    w = str(text).split()
    return [" ".join(w[i:i + CHUNK_WORDS]) for i in range(0, len(w), CHUNK_WORDS)] or [""]


class Finetuner:
    def __init__(self, threads):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(LOCAL)
        self.net = AutoModel.from_pretrained(LOCAL)
        self.init = copy.deepcopy(self.net.state_dict())
        self.tok_ids = {}
        self.te_ids = [self.tok(c, truncation=True, max_length=MAXLEN)["input_ids"] for c in (chunks(t) for t in TEST.state)]

    def ids(self, texts, key):
        if key not in self.tok_ids:
            self.tok_ids[key] = [self.tok(c, truncation=True, max_length=MAXLEN)["input_ids"] for c in (chunks(t) for t in texts)]
        return self.tok_ids[key]

    def embed(self, cids):
        """cid: 每个样本的分段 input_id 列表 → (样本数, 384) 分段均值池化 + L2 归一化后再对各段取平均。"""
        torch = self.torch
        flat = [c for cs in cids for c in cs]
        b = self.tok.pad({"input_ids": flat}, padding=True, return_tensors="pt")
        out = self.net(**b)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        mask = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)
        return torch.stack([pooled[a:b_].mean(0) for a, b_ in zip([0] + list(np.cumsum([len(c) for c in cids])[:-1]),
                                                                     np.cumsum([len(c) for c in cids]))])

    def logits(self, head, cids):
        return head(self.embed(cids))

    def frozen_check(self):
        torch = self.torch
        ref = np.load(os.path.join(OUT, "feat_minilm_test.npy"))
        with torch.no_grad():
            self.net.eval()
            P = np.concatenate([self.embed(self.te_ids[i:i + 64]).numpy() for i in range(0, len(self.te_ids), 64)])
        err = float(np.abs(P - ref).max())
        print(f"[iter14a|冻结核对] 自建前向 vs feat_minilm_test.npy 最大绝对差 = {err:.2e}", flush=True)
        if err > 1e-3:
            raise SystemExit("[iter14a] 自建前向与冻结特征不一致，终止（输入口径不同则结果不可并列）")

    def train(self, cids, y, lr, seed, epochs=None, cids_va=None, y_va=None):
        """从同一初始权重出发训练。epochs 给定 → 固定轮数（无验证）；否则逐 epoch 看折内验证 NLL 早停。
        → (每 epoch 验证 NLL 列表 或 None, 最优 epoch, 早停时折内验证集概率, 线性头)"""
        torch, nn, F = self.torch, self.torch.nn, self.torch.nn.functional
        torch.manual_seed(seed)
        self.net.load_state_dict(self.init)
        head = nn.Linear(self.net.config.hidden_size, K)
        nn.init.zeros_(head.bias)
        opt = torch.optim.AdamW([{"params": self.net.parameters(), "lr": lr}, {"params": head.parameters(), "lr": HEAD_LR}], weight_decay=WD)
        nlls, best, best_ep, bad, P_best = [], np.inf, 1, 0, None
        n_ep = epochs or EPOCHS
        for ep in range(n_ep):
            self.net.train()
            perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed * 1000 + ep))
            for i in range(0, len(y), BATCH):
                ii = perm[i:i + BATCH].numpy()                     # 单元素 torch 索引会被 NumPy 压成标量（batch=1 时标签维度对不上）
                if not len(ii):
                    continue
                loss = F.cross_entropy(self.logits(head, [cids[j] for j in ii]), torch.as_tensor(np.asarray(y)[ii], dtype=torch.long))
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epochs:
                continue
            self.net.eval()
            with torch.no_grad():
                P = torch.cat([F.softmax(self.logits(head, [cids_va[j] for j in range(a, min(a + 64, len(cids_va)))]), 1)
                               for a in range(0, len(cids_va), 64)]).numpy()
                nll = float(-np.log(np.clip(P[np.arange(len(y_va)), y_va], 1e-9, None)).mean())
            nlls.append(nll)
            if nll < best - 1e-4:
                best, best_ep, bad, P_best = nll, ep + 1, 0, P
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        return (None, n_ep, None, head) if epochs else (nlls, best_ep, P_best, head)

    def predict(self, head):
        torch, F = self.torch, self.torch.nn.functional
        self.net.eval()
        with torch.no_grad():
            return torch.cat([F.softmax(self.logits(head, self.te_ids[a:a + 64]), 1) for a in range(0, len(self.te_ids), 64)]).numpy()


def main(sizes, threads, check_only, max_minutes=0):
    t_all = time.time()
    ft = Finetuner(threads)
    ft.frozen_check()
    if check_only:
        print("EXIT=0")
        return
    torch = ft.torch
    C, rows, probs = m.cost_matrix(), [], {}
    for n in sizes:
        for seed in (m.SEEDS if n < len(POOL) else m.SEEDS[:1]):
            if max_minutes and (time.time() - t_all) > max_minutes * 60:
                print(f"[iter14a] 已达时长上限 {max_minutes} 分钟，停止：n={n} seed={seed} 及之后的格未运行", flush=True)
                sizes, stop = [], True
                break
            tg = time.time()
            tr = m._sub(POOL, n, seed)
            cids, y = ft.ids(tr.state, ("pool", n, seed)), tr.y.to_numpy(int)
            folds = [(a, b) for a, b in m._splits(y) if len(np.unique(y[a])) >= 2]
            res = {}
            for lr in LRS:
                bests, eps, oof = [], [], np.full((len(y), K), np.nan)        # m._sub 的逐类取整可能多于 n 条（如 25 → 26）
                for a, b in folds:
                    nlls, bep, P_b, _ = ft.train([cids[j] for j in a], y[a], lr, seed, cids_va=[cids[j] for j in b], y_va=y[b])
                    bests.append(min(nlls)), eps.append(bep)
                    oof[b] = P_b
                res[lr] = {"nll": float(np.mean(bests)), "epochs": int(round(float(np.mean(eps)))), "oof": oof}
            lr_sel = min(LRS, key=lambda r: res[r]["nll"])
            ep_sel = max(1, res[lr_sel]["epochs"])
            _, _, _, head = ft.train(cids, y, lr_sel, seed, epochs=ep_sel)       # 在整个训练子集上按选定的 lr / 轮数重训
            P_te = ft.predict(head)
            oof, ok = res[lr_sel]["oof"], ~np.isnan(res[lr_sel]["oof"]).any(1)     # 只用折外预测完整的样本拟合校准头
            if ok.sum() >= 5 and len(np.unique(y[ok])) >= 2:
                T, bias = m._fit_scale(np.log(np.clip(oof[ok], 1e-6, None)), y[ok], vector=True)
                P_vs = m._softmax(np.log(np.clip(P_te, 1e-6, None)) / T + bias)
            else:                                   # 折外预测不完整：无法拟合校准头，如实退回未校准概率
                P_vs = P_te
            if n >= len(POOL):
                torch.save({"enc": ft.net.state_dict(), "head": head.state_dict(), "lr": lr_sel, "epochs": ep_sel},
                           os.path.join(OUT, "minilm_ft_n300.pt"))
            for name, P in (("minilm-ft", P_te), ("minilm-ft+VS(oof)", P_vs)):
                rows.append({"method": name, "n_train": n, "seed": seed, "lr_selected": lr_sel, "epochs_selected": ep_sel,
                             "cv_nll": {str(r): round(res[r]["nll"], 4) for r in LRS}, "cv_epochs": {str(r): res[r]["epochs"] for r in LRS},
                             "n_folds": len(folds), **m.metrics(YTE, P, C)})
                probs[(name, n, seed)] = P
            print(f"[iter14a] n={n} seed={seed} lr={lr_sel:g} epochs={ep_sel} ({time.time() - tg:.0f}s) "
                  f"cost ft={rows[-2]['cost']:.4f} ft+VS={rows[-1]['cost']:.4f} | f1_b ft={rows[-2]['macro_f1_bayes']:.3f} "
                  f"ft+VS={rows[-1]['macro_f1_bayes']:.3f} | 累计 {time.time() - t_all:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "iter14a_minilm_ft_metrics.csv"), index=False)
            keys = sorted(probs)
            np.savez_compressed(os.path.join(OUT, "iter14a_minilm_ft_probs.npz"), sample_id=TEST.sample_id.to_numpy(str), y=YTE,
                                method=np.array([k[0] for k in keys]), n_train=np.array([k[1] for k in keys]),
                                seed=np.array([k[2] for k in keys]), P=np.stack([probs[k] for k in keys]))
    df = pd.DataFrame(rows)
    if not len(df):
        print("ITER14A_DONE (无任何完成的格)", flush=True)
        return
    pd.set_option("display.width", 250)
    print("\n===== B1.1 MiniLM 端到端微调（测试集 301 条，k=5 代价矩阵；各种子均值）=====")
    for met in ("cost", "macro_f1_bayes", "acc_bayes", "nll", "brier"):
        print(f"--- {met} ---")
        print(df.pivot_table(index=["method"], columns="n_train", values=met, aggfunc="mean").round(4).to_string())
    print("ITER14A_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="25,50,100,200,300")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--check-only", action="store_true", help="只做冻结特征核对，不训练")
    ap.add_argument("--max-minutes", type=float, default=0, help="总时长上限（分钟）；到点后不再开始新的格，0 = 不限")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    main([int(x) for x in a.sizes.split(",")], a.threads, a.check_only, a.max_minutes)
    print("EXIT=0")
