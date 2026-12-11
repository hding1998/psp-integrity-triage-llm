# -*- coding: utf-8 -*-
"""路径 2 补全实验（迭代实验 11c）：同尺寸 4B 对决——Tev1-4B (tev1:latest) on PHMSA 自由长文本。

目的：与 qwen3.5:4b (zsf/zsp/fsf) 在完全相同的 301 条 OOT 测试集、完全相同的 300 词输入、
      完全相同的非对称 5× 代价矩阵下做严格同尺寸 4B 对比，并产出与 exp_iter11_phmsa_pilot.py
      100% 兼容的 runs/pilot_phmsa/s1_zs4b.jsonl（支持直接 eval --variant zs4b,qzsp）。

队列顺序：
  1) 全部 test 301 条（按类别分层轮转交错，前 ~80-100 条即均匀覆盖全 8 类，可无偏中期观测）；
  2) 若 --scope test_plus_early：接着跑训练池 n<=100 早批（seed 42 优先，再补 seed 123/2024 缺口），
     用于评估 Tev1-4B 经 n=25/50/100 独立校准后的表现。

用法：
  python exp_iter11c_tev1_4b.py --scope test_plus_early [--wait-pid 20800]
"""
import argparse
import json
import os
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg  # noqa: E402
import exp_iter11_phmsa_pilot as p11  # noqa: E402

VARIANT = "zs4b"
MODEL = cfg.M_S1_LARGE
OUT = p11.OUT
CK_PATH = os.path.join(OUT, f"s1_{VARIANT}.jsonl")


def _pid_alive(pid):
    if not pid:
        return False
    r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                       capture_output=True, text=True)
    return str(pid) in r.stdout


def _unload_model(client, model_name):
    for endpoint, payload in (
        ("/api/chat", {"model": model_name, "messages": [], "keep_alive": 0}),
        ("/api/generate", {"model": model_name, "prompt": "", "keep_alive": 0}),
    ):
        try:
            r = client.post(f"{cfg.OLLAMA_BASE}{endpoint}", json=payload, timeout=30)
            if r.status_code == 200:
                print(f"[4b] unloaded {model_name} via {endpoint}", flush=True)
                return
        except Exception:  # noqa: BLE001
            continue


def _stratified_interleave(df):
    """按类别分层轮转交错，使前缀子集均匀覆盖全部 8 类，不改变最终全量集合。"""
    groups = [g.reset_index(drop=True) for _, g in df.groupby("y", sort=True)]
    # 按组大小降序优先轮转，比例大致对齐整体先验
    groups.sort(key=len, reverse=True)
    order = []
    ptrs = [0] * len(groups)
    total = len(df)
    while len(order) < total:
        # 每次挑进度比例 (ptr / len) 最小的组，实现严格按真实先验比例交错
        best_i = min((i for i in range(len(groups)) if ptrs[i] < len(groups[i])),
                     key=lambda i: ptrs[i] / len(groups[i]))
        order.append(groups[best_i].iloc[ptrs[best_i]])
        ptrs[best_i] += 1
    return pd.DataFrame(order).reset_index(drop=True)


def _build_queue(frame, scope):
    test = _stratified_interleave(frame[frame.split == "test"].copy())
    if scope == "test":
        return test
    pool = frame[frame.split == "pool"].copy()
    # 先跑 seed=42 的 n=100（按类交错），再补 seed=123, 2024 的 n=100 缺口
    s42_ids = set(p11._sub(pool, 100, 42).sample_id)
    early_other_ids = set()
    for sd in p11.SEEDS:
        if sd != 42:
            early_other_ids |= set(p11._sub(pool, 100, sd).sample_id)
    early_other_ids -= s42_ids
    p1 = _stratified_interleave(pool[pool.sample_id.isin(s42_ids)].copy())
    p2 = _stratified_interleave(pool[pool.sample_id.isin(early_other_ids)].copy())
    if scope == "test_plus_early":
        return pd.concat([test, p1, p2], ignore_index=True)
    rest = pool[~pool.sample_id.isin(s42_ids | early_other_ids)].copy()
    return pd.concat([test, p1, p2, rest], ignore_index=True)


def _quick_test_report():
    """仅只读汇报当前 s1_zs4b 在已完成 test 样本上的零样本指标（含同样本 vs qwen_zsp）。"""
    if not os.path.exists(CK_PATH):
        return
    try:
        s1, P, _ = p11.load_s1(VARIANT)
        te = s1[s1.split == "test"]
        if len(te) == 0:
            return
        idx = te.index.to_numpy()
        y = te.y.to_numpy(int)
        C = p11.cost_matrix()
        met = p11.metrics(y, P[idx], C)
        n_cls = int(len(np.unique(y)))
        print(f"  [live test n={len(te)}/301, classes={n_cls}/8] "
              f"cost={met['cost']:.4f} acc_b={met['acc_bayes']:.4f} f1_b={met['macro_f1_bayes']:.4f} "
              f"acc_a={met['acc_argmax']:.4f} brier={met['brier']:.4f} nll={met['nll']:.4f}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"  [live report skipped: {e!r}]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["test", "test_plus_early", "all"], default="test_plus_early")
    ap.add_argument("--wait-pid", type=int, default=0)
    ap.add_argument("--run-qwen-analyse", action="store_true")
    a = ap.parse_args()

    if a.wait_pid and _pid_alive(a.wait_pid):
        print(f"[4b] waiting for PID {a.wait_pid} to finish...", flush=True)
        while _pid_alive(a.wait_pid):
            time.sleep(30)
        print(f"[4b] PID {a.wait_pid} finished at {time.strftime('%H:%M:%S')}", flush=True)
        if a.run_qwen_analyse:
            print("[4b] running exp_iter11b_qwen.py analyse...", flush=True)
            subprocess.run([sys.executable, "exp_iter11b_qwen.py", "analyse"], check=False)

    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    queue = _build_queue(frame, a.scope)

    done = set()
    if os.path.exists(CK_PATH):
        done = {r["sample_id"] for r in p11._read_jsonl(CK_PATH) if not r.get("error")}
    todo = queue[~queue.sample_id.isin(done)].reset_index(drop=True)
    n_test_target = int((queue.split == "test").sum())
    n_pool_target = int((queue.split == "pool").sum())
    print(f"[s1|{VARIANT}] model={MODEL} scope={a.scope} target={len(queue)} "
          f"(test={n_test_target}, pool={n_pool_target}) done={len(done)} todo={len(todo)}", flush=True)

    q = p11.questions()
    with httpx.Client(trust_env=False, timeout=600) as client:
        _unload_model(client, cfg.M_GEN_4B)
        _unload_model(client, cfg.M_S1_SMALL)
        time.sleep(10)

        t0 = time.time()
        test_done_reported = (len(todo[todo.split == "test"]) == 0)
        with open(CK_PATH, "a", encoding="utf-8") as f:
            for k, (_, row) in enumerate(todo.iterrows()):
                rec = {"sample_id": row.sample_id, "variant": VARIANT, "model": MODEL, "split": row.split}
                for attempt in range(3):
                    ts = time.time()
                    try:
                        r = client.post(f"{cfg.OLLAMA_BASE}/v1/systemone",
                                        json={"model": MODEL, "state": row.state, "questions": q})
                        if r.status_code == 200:
                            j = r.json()
                            rec.update(answers=j.get("answers", {}), usage=j.get("usage"),
                                       latency_s=round(time.time() - ts, 2),
                                       state_words=len(str(row.state).split()))
                            rec.pop("error", None)
                            break
                        rec["error"] = f"http {r.status_code}"
                    except Exception as e:  # noqa: BLE001
                        rec["error"] = repr(e)[:200]
                    time.sleep(5 * (attempt + 1))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()

                done_now = k + 1
                if done_now <= 5 or done_now % 10 == 0 or done_now == len(todo):
                    avg_s = (time.time() - t0) / done_now
                    eta_min = avg_s * (len(todo) - done_now) / 60.0
                    print(f"[s1|{VARIANT}] {done_now}/{len(todo)} ({row.split}) "
                          f"last={rec.get('latency_s')}s avg={avg_s:.1f}s ETA={eta_min:.0f}m err={rec.get('error')}",
                          flush=True)
                    if done_now % 20 == 0 or done_now == len(todo):
                        _quick_test_report()

                if not test_done_reported and row.split == "test":
                    rem_test = int((todo.iloc[k + 1:].split == "test").sum())
                    if rem_test == 0:
                        test_done_reported = True
                        print(f"[s1|{VARIANT}] ALL {n_test_target} TEST SAMPLES COMPLETE at {time.strftime('%H:%M:%S')}!",
                              flush=True)
                        _quick_test_report()

    print(f"S1_{VARIANT.upper()}_DONE at {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
