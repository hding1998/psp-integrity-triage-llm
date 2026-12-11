# -*- coding: utf-8 -*-
"""iter19b：8-shot 硬标签提示（Qwen3.5-4B，fsf）的空闲延迟补测（投稿回填用）。

背景：空闲延迟基准 iter14d 只测了零样本硬标签（qzsf）；正文表 1 与补充材料表 S2 的 8-shot 行需要同一口径的
空闲延迟，不能用零样本的 24.32 s 顶替。本脚本只计时、不参与任何指标计算。

口径与 exp_iter14d 逐项一致（直接复用其函数）：同一批 30 条分层样本（叙述词数三分位 × 威胁/非威胁，每层 5 条，
GLOBAL_SEED 抽样）、同一对 2 条预热样本、开始前卸载其它 Ollama 模型（keep_alive=0）并等待 5 s、预热后开始采样内存。
提示词与 exp_iter11b 的 fsf 模式逐字相同：8 条训练池示例（每类 1 条，各取前 60 词）+ 同一指令后缀，
num_predict=8、temperature=0、think=False、非流式。

前置条件：除本脚本外没有其它 exp_iter* Python 进程（实验链已收官）；否则等待，最多 --wait-min 分钟后以退出码 2 跳过。
产出：runs/pilot_phmsa/iter14d_clean_latency_qzsf8.csv（汇总一行，列同 iter14d 合并表）
      runs/pilot_phmsa/iter14d_clean_latency_qzsf8_calls.csv（逐次调用）。不覆盖任何既有文件。

用法：OMP_NUM_THREADS=1 python exp_iter19b_qzsf8_latency.py [--n 30] [--wait-min 5]
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg  # noqa: E402
import exp_iter14d_latency_bench as b14d  # noqa: E402  只复用 pick / MemPeak / other_experiments_running / 提示词构造，不触发其它模型

KEY, LABEL = "qzsf8", "Qwen3.5-4B fsf（8-shot 硬标签）"


def log(msg):
    print(f"[iter19b] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def main(n, wait_min):
    hits, t0 = b14d.other_experiments_running(), time.time()
    while hits and (time.time() - t0) < wait_min * 60:
        log(f"仍有实验进程在跑，等待空闲：{hits}")
        time.sleep(60)
        hits = b14d.other_experiments_running()
    if hits:
        log(f"等待 {wait_min} 分钟后仍有实验进程，跳过（延迟必须在空闲状态测）：{hits}")
        print("ITER19B_SKIPPED busy", flush=True)
        return False
    out = b14d.OUT
    dst = [os.path.join(out, f"iter14d_clean_latency_{KEY}{s}.csv") for s in ("", "_calls")]
    if all(os.path.exists(p) for p in dst):
        log(f"结果已存在，不重测：{[os.path.basename(p) for p in dst]}")
        print("ITER19B_DONE", flush=True)
        return True
    bench = b14d.pick(n)
    warm = b14d.TEST[~b14d.TEST.sample_id.isin(bench.sample_id)].sample(2, random_state=1)
    shots = b14d.q11b._shots(b14d.POOL)
    _, labels = b14d.q11b._prefix(b14d.m.questions())
    text_of = lambda s: (b14d.q11b.build_prompt(s, shots) +  # noqa: E731  与 exp_iter11b 的 fsf 分支逐字相同
                         "\n\nWhat is the root cause category of this incident? Answer with EXACTLY ONE code from: " + labels +
                         ". No explanation, no punctuation, just the code.\nCode:")
    log(f"基准样本 {len(bench)} 条：{bench.groupby(['bin', 'threat']).size().to_dict()}；词数中位 "
        f"{int(bench.state.str.split().str.len().median())}；示例 {len(shots.splitlines())} 条")
    client = httpx.Client(trust_env=False, timeout=1800)
    for other in {cfg.M_S1_LARGE, cfg.M_S1_SMALL}:
        try:
            client.post(f"{cfg.OLLAMA_BASE}/api/generate", json={"model": other, "keep_alive": 0}, timeout=120)
        except Exception:  # noqa: BLE001
            pass
    time.sleep(5)
    for _, r in warm.iterrows():
        client.post(f"{cfg.OLLAMA_BASE}/api/chat", json={"model": cfg.M_GEN_4B, "messages": [{"role": "user", "content": text_of(r.state)}],
                                                          "think": False, "stream": False, "options": {"num_predict": 8, "temperature": 0.0}}, timeout=1800)
    mem = b14d.MemPeak("ollama")                  # 基线 = 预热后（模型已驻留）
    mem.start()
    calls, lat = [], []
    for _, r in bench.iterrows():
        t = time.time()
        j = client.post(f"{cfg.OLLAMA_BASE}/api/chat", json={"model": cfg.M_GEN_4B, "messages": [{"role": "user", "content": text_of(r.state)}],
                                                             "think": False, "stream": False, "options": {"num_predict": 8, "temperature": 0.0}},
                        timeout=1800).json()
        lat.append(time.time() - t)
        calls.append({"model": LABEL, "key": KEY, "sample_id": r.sample_id, "words": len(r.state.split()), "latency_s": lat[-1],
                      "input_tokens": j.get("prompt_eval_count"), "output_tokens": j.get("eval_count")})
        log(f"{len(lat)}/{len(bench)} last={lat[-1]:.2f}s")
    base, peak = mem.stop()
    client.close()
    a = np.array(lat)
    rec = {"model": LABEL, "key": KEY, "what": cfg.M_GEN_4B + "，/api/chat，8-shot，think=False，num_predict=8", "params": "4.7B", "quant": "Q4",
           "n_calls": len(a), "threads": "Ollama 默认（全部核心）", "latency_median_s": float(np.median(a)), "latency_mean_s": float(a.mean()),
           "latency_p90_s": float(np.quantile(a, 0.9)), "latency_min_s": float(a.min()), "latency_max_s": float(a.max()),
           "rss_base_mb": base, "rss_peak_mb": peak, "rss_delta_mb": peak - base,
           "input_tokens_mean": float(np.mean([c["input_tokens"] for c in calls])), "output_tokens_mean": float(np.mean([c["output_tokens"] for c in calls]))}
    pd.DataFrame([rec]).to_csv(dst[0], index=False)
    pd.DataFrame(calls).to_csv(dst[1], index=False)
    log(f"{LABEL}: 中位 {np.median(a):.2f}s P90 {np.quantile(a, 0.9):.2f}s 输入 {rec['input_tokens_mean']:.0f} 输出 {rec['output_tokens_mean']:.1f} token")
    print("ITER19B_DONE", flush=True)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--wait-min", type=float, default=5)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if not main(a.n, a.wait_min):
        sys.exit(2)
    print("EXIT=0")
