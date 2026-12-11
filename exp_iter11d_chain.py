# -*- coding: utf-8 -*-
"""路径 2 补全实验（迭代实验 11d）：Tev1-4B 对照结束后的自动接棒（零 API 费用）。

4B 对照（exp_iter11c_tev1_4b.py）运行期间内存不足以同时加载 qwen3.5:4b，因此排队执行：
  1) 等 exp_iter11c_tev1_4b.py 进程结束；
  2) Qwen zsp 补跑与 4B 对照完全相同的 213 条训练池样本（同一提示词，写入 qwen_zsp_pool.jsonl，
     使"Tev1-4B 校准后 vs Qwen 校准后"成为同口径比较，不再拿校准后的一方去比零样本的另一方）；
  3) 重新导出 s1_q*.jsonl；
  4) 三方评估 eval --variant zs,zs4b,qzsp。
4B 若提前中断且 --patience-min 分钟内无人重启，仍照常执行 2)-4)；评估脚本会把不完整的结果写入 *_partial 文件，
不覆盖最终表。

用法：
  python exp_iter11d_chain.py [--patience-min 30]
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exp_iter11_phmsa_pilot as p11  # noqa: E402

OUT = p11.OUT
CK_4B = os.path.join(OUT, "s1_zs4b.jsonl")
N_TEST, N_POOL_EARLY = 301, 213
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")


def log(msg):
    print(f"[chain] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _py_cmds():
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
                       capture_output=True, text=True, errors="replace")
    return [l for l in (r.stdout or "").splitlines() if l.strip()]


def _script_running(name):
    return [c for c in _py_cmds() if name in c]


def wait_while(name):
    while True:
        procs = _script_running(name)
        if not procs:
            return
        log(f"{name} 仍在运行（{len(procs)} 个进程），等待中 ...")
        time.sleep(60)


def valid_counts(path):
    c = {"test": 0, "pool": 0}
    if os.path.exists(path):
        for r in p11._read_jsonl(path):
            if not r.get("error") and r.get("split") in c:
                c[r["split"]] += 1
    return c


def step(args):
    log("运行: " + " ".join(args))
    r = subprocess.run(args, cwd=os.path.dirname(os.path.abspath(__file__)), env=ENV)
    if r.returncode != 0:
        raise SystemExit(f"[chain] 步骤失败（exit={r.returncode}）：{' '.join(args)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patience-min", type=int, default=30)
    a = ap.parse_args()

    wait_while("exp_iter11c_tev1_4b.py")
    waited = 0
    while True:
        c = valid_counts(CK_4B)
        if (c["test"] >= N_TEST and c["pool"] >= N_POOL_EARLY) or waited >= a.patience_min:
            break
        log(f"4B 对照未完成（test {c['test']}/{N_TEST}, pool {c['pool']}/{N_POOL_EARLY}），"
            f"等待是否有人重启（{waited}/{a.patience_min} 分钟）...")
        time.sleep(60)
        waited += 1
        if _script_running("exp_iter11c_tev1_4b.py"):
            waited = 0
            wait_while("exp_iter11c_tev1_4b.py")
    c = valid_counts(CK_4B)
    log(f"4B 对照结束：test {c['test']}/{N_TEST}, pool {c['pool']}/{N_POOL_EARLY}")

    wait_while("exp_iter11b_qwen.py")        # 另有 Qwen 任务在跑时不重复启动
    step([sys.executable, "-u", "exp_iter11b_qwen.py", "run", "--modes", "zsp", "--split", "pool_early"])
    step([sys.executable, "-u", "exp_iter11b_qwen.py", "export"])
    wait_while("exp_iter11_phmsa_pilot.py")
    step([sys.executable, "-u", "exp_iter11_phmsa_pilot.py", "eval", "--variant", "zs,zs4b,qzsp"])
    log("全部完成")


if __name__ == "__main__":
    main()
