# -*- coding: utf-8 -*-
"""Stage B2（路线 B）：空闲纯净延迟基准（exp_iter14d）。规格见 实验协议 Stage B2。

目的：既有延迟都是在“推理 + 离线脚本并行”的负载下测得的，偏保守且不可比；这里在无其他实验进程的空闲状态下，
对同一批 30 条分层样本（叙述词数三分位 × 威胁/非威胁 = 6 层，每层 5 条，GLOBAL_SEED 抽样）逐个模型实测。

口径：每个模型开始前卸载其它 Ollama 模型（keep_alive=0），先用 2 条非基准样本预热，再顺序跑 30 条；
汇报中位 / 均值 / P90 延迟、内存增量、平均输入 / 输出 token。
  * Ollama 模型：内存增量 = ollama 进程 RSS 峰值 − 预热后基线（即模型驻留占用）；
  * 进程内模型（TF-IDF+LR、MiniLM+LR、MiniLM-FT、Laya）：单条样本端到端（编码 + 预测）耗时，不含一次性加载；
    内存增量 = 本进程 RSS 峰值 − 加载前基线。
透明披露：参数量、量化、每次请求的问题数 / 输出方式不同，绝对延迟只作量级参考。

前置条件：除本脚本（及其父进程，即只睡眠不占 CPU 的接棒守护）外没有其它 exp_iter* Python 进程（否则等待，最多 --wait-min 分钟后跳过）。
产出：runs/pilot_phmsa/iter14d_clean_latency.csv（逐模型汇总）、iter14d_clean_latency_calls.csv（逐次调用）。

用法：
  python exp_iter14d_latency_bench.py [--n 30] [--models tfidf,minilm] [--wait-min 600] [--list]
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg  # noqa: E402
import exp_iter11_phmsa_pilot as m  # noqa: E402
import exp_iter11b_qwen as q11b  # noqa: E402

OUT, K = m.OUT, m.K
NAMES = ("tfidf", "minilm", "minilm_ft", "laya", "zs08", "zs4b", "qzsf", "qzsp", "qzslp")
META = {
    "tfidf": ("TF-IDF+LR (n=300)", "sklearn 稀疏逻辑回归（词 + 字符 n-gram）", "-", "-", "单线程 sklearn"),
    "minilm": ("MiniLM+LR (n=300, 线性探针)", "all-MiniLM-L6-v2 冻结编码 + 逻辑回归", "22M", "fp32", "torch 半数核心"),
    "minilm_ft": ("MiniLM-FT (n=300, 全参数微调)", "all-MiniLM-L6-v2 微调 + 线性头", "22M", "fp32", "torch 半数核心"),
    "laya": ("Laya (开源 System-1)", "convaiinnovations/laya-*", "见权重", "fp32", "torch 半数核心"),
    "zs08": ("Tev1-0.8B", "tev1:0.8b，/v1/systemone，1 主问 + 4 概念问 + 1 评分问", "0.77B", "Q8_0", "Ollama 默认（全部核心）"),
    "zs4b": ("Tev1-4B", "tev1:latest，/v1/systemone，1 主问 + 4 概念问 + 1 评分问", "4.3B", "Q8_0", "Ollama 默认（全部核心）"),
    "qzsf": ("Qwen3.5-4B zsf（硬标签）", cfg.M_GEN_4B + "，/api/chat，think=False，num_predict=8", "4.7B", "Q4", "Ollama 默认（全部核心）"),
    "qzsp": ("Qwen3.5-4B zsp（JSON 概率）", cfg.M_GEN_4B + "，/api/chat，think=False，num_predict=160", "4.7B", "Q4", "Ollama 默认（全部核心）"),
    "qzslp": ("Qwen3.5-4B zslp（原生首 token logprobs）", cfg.M_GEN_4B + "，/api/chat，logprobs top-20，num_predict=1", "4.7B", "Q4",
              "Ollama 默认（全部核心）"),
}
OLLAMA_MODELS = {"zs08": cfg.M_S1_SMALL, "zs4b": cfg.M_S1_LARGE, "qzsf": cfg.M_GEN_4B, "qzsp": cfg.M_GEN_4B, "qzslp": cfg.M_GEN_4B}
FRAME = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
POOL, TEST = FRAME[FRAME.split == "pool"].reset_index(drop=True), FRAME[FRAME.split == "test"].reset_index(drop=True)


def log(msg):
    print(f"[iter14d] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def other_experiments_running():
    """其它实验进程；本脚本自己与拉起它的父进程（接棒守护，只睡眠）不计入。"""
    me, skip, hits = os.getpid(), {os.getpid(), os.getppid()}, []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = " ".join(p.info.get("cmdline") or [])
            if p.info["pid"] not in skip and "python" in (p.info.get("name") or "").lower() and "exp_iter" in cmd:
                hits.append(f"{p.info['pid']}:{cmd[-70:]}")
        except Exception:  # noqa: BLE001
            continue
    return hits


class MemPeak:
    """后台线程每 0.5 s 采样 RSS（MB）：target = 'ollama'（ollama 相关进程合计）或 'self'（本进程）。"""
    def __init__(self, target):
        self.target, self.base, self.peak, self._stop = target, 0.0, 0.0, threading.Event()

    def rss(self):
        if self.target == "self":
            return psutil.Process().memory_info().rss / 2 ** 20
        tot = 0.0
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                if (p.info.get("name") or "").lower().startswith("ollama"):
                    tot += p.info["memory_info"].rss
            except Exception:  # noqa: BLE001
                continue
        return tot / 2 ** 20

    def start(self):
        self.base = self.peak = self.rss()

        def loop():
            while not self._stop.is_set():
                self.peak = max(self.peak, self.rss())
                time.sleep(0.5)
        threading.Thread(target=loop, daemon=True).start()

    def stop(self):
        self.peak = max(self.peak, self.rss())
        self._stop.set()
        return self.base, self.peak


def pick(n):
    """叙述词数三分位 × 威胁 / 非威胁，每层 n/6 条。"""
    te = TEST.copy()
    te["bin"] = pd.qcut(te.state.str.split().str.len().rank(method="first"), 3, labels=["short", "mid", "long"])
    te["threat"] = te.y.isin(list(m.INTEGRITY))
    per = max(1, n // 6)
    return te.groupby(["bin", "threat"], group_keys=False).apply(lambda g: g.sample(min(per, len(g)), random_state=cfg.GLOBAL_SEED))


def ft_weights():
    """已落盘的微调权重里训练子集最大的一份 → (n, 路径)。延迟只取决于计算图，与用哪一份权重无关。"""
    for n in (300, 200, 100, 50, 25):
        p = os.path.join(OUT, f"minilm_ft_n{n}.pt")
        if os.path.exists(p):
            return n, p
    raise FileNotFoundError(f"未找到 minilm_ft_n*.pt 权重（{OUT}）")


def inprocess(name, threads):
    """进程内模型 → state → (延迟 s, 输入 token 数 或 None, 输出 token 数 或 None)。"""
    import torch
    torch.set_num_threads(threads)
    if name == "tfidf":
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer
        w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=50000, sublinear_tf=True)
        lr = m.fit_lr(hstack([w.fit_transform(POOL.state), c.fit_transform(POOL.state)]).tocsr(), POOL.y.to_numpy(int))

        def call(s):
            t = time.time()
            x = hstack([w.transform([s]), c.transform([s])]).tocsr()
            lr.predict_proba(x)
            return time.time() - t, int(x.nnz), None
        return call, "单线程 sklearn（逻辑回归 lbfgs）"
    if name in ("minilm", "minilm_ft"):
        from transformers import AutoModel, AutoTokenizer
        local = os.path.join(OUT, "minilm")
        tok, net = AutoTokenizer.from_pretrained(local), AutoModel.from_pretrained(local)
        net.eval()
        if name == "minilm_ft":
            sd = torch.load(ft_weights()[1], map_location="cpu")
            net.load_state_dict(sd["enc"])
            head = torch.nn.Linear(net.config.hidden_size, K)
            head.load_state_dict(sd["head"])
            head.eval()
            lr = None
        else:
            lr, head = m.fit_lr(np.load(os.path.join(OUT, "feat_minilm_pool.npy")), POOL.y.to_numpy(int)), None

        def call(s):
            t = time.time()
            w = s.split()
            b = tok([" ".join(w[i:i + 150]) for i in range(0, len(w), 150)] or [""], padding=True, truncation=True, max_length=256,
                    return_tensors="pt")
            with torch.no_grad():
                h = net(**b).last_hidden_state
                mk = b["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = torch.nn.functional.normalize((h * mk).sum(1) / mk.sum(1).clamp(min=1), dim=-1).mean(0).numpy()[None]
                torch.softmax(head(torch.tensor(e)), 1).numpy() if head is not None else lr.predict_proba(e)
            return time.time() - t, int(b["attention_mask"].sum()), None
        return call, f"torch {threads} 线程"
    if name == "laya":
        import exp_iter14c_laya as q14c
        try:
            passed = json.load(open(q14c.GATE, encoding="utf-8")).get("pass") is True
        except Exception:  # noqa: BLE001
            passed = False
        if not passed:                                   # 止损门未过的模型不重试安装 / 下载
            raise RuntimeError("Laya 未通过止损门（或未运行），延迟基准跳过")
        laya, err, _ = q14c.import_laya()
        if laya is None:
            raise RuntimeError(err)
        ag, _ = q14c.make_agent(laya, q14c.REPOS[0], threads)
        qs = q14c.questions()

        def call(s):
            t = time.time()
            q14c.predict(ag, s, qs)
            return time.time() - t, None, None
        return call, f"torch {threads} 线程"
    raise KeyError(name)


def ollama_call(client, name, state):
    if name in ("zs08", "zs4b"):
        t = time.time()
        j = client.post(f"{cfg.OLLAMA_BASE}/v1/systemone", json={"model": OLLAMA_MODELS[name], "state": state, "questions": m.questions()},
                        timeout=1800).json()
        u = j.get("usage") or {}
        return time.time() - t, u.get("prompt_tokens") or u.get("input_tokens"), u.get("completion_tokens") or u.get("output_tokens")
    _, labels = q11b._prefix(m.questions())
    if name == "qzsp":
        text = (q11b.build_prompt(state) + "\n\nEstimate the probability that each cause category is the root cause. Answer with ONLY a JSON "
                "object that maps each of these codes to a probability between 0 and 1: " + labels +
                ". The probabilities must sum to 1. Example format: {\"" + m.SHORT[0] + "\": 0.1, \"" + m.SHORT[1] + "\": 0.9}.")
        body, extra = {"num_predict": 160, "temperature": 0.0}, {}
    elif name == "qzsf":
        text = (q11b.build_prompt(state) + "\n\nWhat is the root cause category of this incident? Answer with EXACTLY ONE code from: " + labels +
                ". No explanation, no punctuation, just the code.\nCode:")
        body, extra = {"num_predict": 8, "temperature": 0.0}, {}
    else:
        import exp_iter14b_qwen_logprobs as q14b
        text, body, extra = q14b.build_prompt(state), {"num_predict": 1, "temperature": 0.0}, {"logprobs": True, "top_logprobs": 20}
    t = time.time()
    j = client.post(f"{cfg.OLLAMA_BASE}/api/chat", json={"model": OLLAMA_MODELS[name], "messages": [{"role": "user", "content": text}],
                                                         "think": False, "stream": False, "options": body, **extra}, timeout=1800).json()
    return time.time() - t, j.get("prompt_eval_count"), j.get("eval_count")


def main(n, models, wait_min, threads, tag=""):
    hits, t0 = other_experiments_running(), time.time()
    while hits and (time.time() - t0) < wait_min * 60:
        log(f"仍有实验进程在跑，等待空闲：{hits}")
        time.sleep(60)
        hits = other_experiments_running()
    if hits:
        log(f"等待 {wait_min} 分钟后仍有实验进程，跳过（延迟必须在空闲状态测）：{hits}")
        print("ITER14D_SKIPPED busy", flush=True)
        return False
    sfx = f"_{tag}" if tag else ""                    # 带 tag 时另存，不覆盖全模型表
    bench = pick(n)
    warm = TEST[~TEST.sample_id.isin(bench.sample_id)].sample(2, random_state=1)
    log(f"基准样本 {len(bench)} 条：{bench.groupby(['bin', 'threat']).size().to_dict()}；词数中位 {int(bench.state.str.split().str.len().median())}")
    calls, summ = [], []
    client = httpx.Client(trust_env=False, timeout=1800)
    for name in models:
        meta = META[name]
        try:
            label = f"MiniLM-FT (n={ft_weights()[0]}, 全参数微调)" if name == "minilm_ft" else meta[0]
        except FileNotFoundError:
            label = meta[0]
        rec = {"model": label, "key": name, "what": meta[1], "params": meta[2], "quant": meta[3], "n_calls": 0}
        t_model = time.time()
        try:
            if name in OLLAMA_MODELS:
                for other in {cfg.M_S1_LARGE, cfg.M_S1_SMALL, cfg.M_GEN_4B} - {OLLAMA_MODELS[name]}:
                    try:
                        client.post(f"{cfg.OLLAMA_BASE}/api/generate", json={"model": other, "keep_alive": 0}, timeout=120)
                    except Exception:  # noqa: BLE001
                        pass
                time.sleep(5)
                call = lambda s, nm=name: ollama_call(client, nm, s)  # noqa: E731
                rec["threads"] = meta[4]
                for _, r in warm.iterrows():
                    call(r.state)
                mem = MemPeak("ollama")                       # 基线 = 预热后（模型已驻留）
            else:
                mem = MemPeak("self")                         # 基线 = 加载前
                call, rec["threads"] = inprocess(name, threads)
                for _, r in warm.iterrows():
                    call(r.state)
            mem.start()
            lat = []
            for _, r in bench.iterrows():
                lat_s, n_in, n_out = call(r.state)
                lat.append(lat_s)
                calls.append({"model": label, "key": name, "sample_id": r.sample_id, "words": len(r.state.split()), "latency_s": lat_s,
                              "input_tokens": n_in, "output_tokens": n_out})
            base, peak = mem.stop()
            a = np.array(lat)
            mine = [c for c in calls if c["key"] == name]

            def mean_or_nan(key):
                v = [c[key] for c in mine if c[key] is not None]
                return float(np.mean(v)) if v else np.nan
            rec.update({"n_calls": len(a), "latency_median_s": float(np.median(a)), "latency_mean_s": float(a.mean()),
                        "latency_p90_s": float(np.quantile(a, 0.9)), "latency_min_s": float(a.min()), "latency_max_s": float(a.max()),
                        "rss_base_mb": base, "rss_peak_mb": peak, "rss_delta_mb": peak - base,
                        "input_tokens_mean": mean_or_nan("input_tokens"), "output_tokens_mean": mean_or_nan("output_tokens")})
            log(f"{label}: 中位 {np.median(a):.2f}s P90 {np.quantile(a, 0.9):.2f}s 内存增量 {peak - base:.0f} MB（{time.time() - t_model:.0f}s）")
        except Exception as e:  # noqa: BLE001
            log(f"{label} 失败：{e!r}"[:300])
            rec["error"] = repr(e)[:200]
        summ.append(rec)
        pd.DataFrame(summ).to_csv(os.path.join(OUT, f"iter14d_clean_latency{sfx}.csv"), index=False)
        pd.DataFrame(calls).to_csv(os.path.join(OUT, f"iter14d_clean_latency{sfx}_calls.csv"), index=False)
    client.close()
    d = pd.DataFrame(summ)
    pd.set_option("display.width", 250)
    cols = [c for c in ("model", "n_calls", "latency_median_s", "latency_mean_s", "latency_p90_s", "rss_delta_mb", "input_tokens_mean",
                        "output_tokens_mean", "error") if c in d.columns]
    print("\n===== B2 空闲延迟基准 =====")
    print(d[cols].round(2).to_string(index=False))
    print("ITER14D_DONE", flush=True)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--models", default=",".join(NAMES))
    ap.add_argument("--wait-min", type=float, default=600)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--tag", default="", help="非空时结果另存为 iter14d_clean_latency_<tag>.csv，不覆盖全模型表")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if a.list:
        for k_, v in META.items():
            print(k_, "|", v[0])
    else:
        if not main(a.n, [x.strip() for x in a.models.split(",") if x.strip()], a.wait_min, a.threads, a.tag):
            sys.exit(2)                           # 机器忙被跳过：必须让接棒守护看见
    print("EXIT=0")
