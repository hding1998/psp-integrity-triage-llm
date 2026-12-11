# -*- coding: utf-8 -*-
"""Stage B1.2（路线 B）：Qwen3.5-4B 原生首 token logprobs 对照（exp_iter14b）。规格见 实验协议 Stage B1.2。

动机：既有 Qwen-zsp 让模型“写出”JSON 概率，存在零概率支撑塌缩；这里改读模型在 A–H 八个类别字母上的原生
log-softmax 概率（logprobs=True, top_logprobs=20, think=False, num_predict=1），让 Qwen 走与 Tev1 原生概率头
同构的“校准 + Bayes 决策”评估，堵住“对生成式模型不公平”的审稿质疑。

任务说明与类别定义与 zsf / zsp 完全相同（复用 exp_iter11b_qwen.build_prompt 的前缀与 incident 文本），
只把输出约束换成单个字母 A–H（与 m.SHORT 顺序一一对应）。
未进入 top-20 的字母取 min(top-20) − 2.0，再在 8 个字母上归一化；同时汇报 top20_mass（top-20 概率质量均值）。

止损门（先跑 5 条冒烟）：接口不返回 logprobs、或多数样本的 top-20 里几乎找不到类别字母 → 记录到
iter14b_qwen_logprobs_gate.json 后以退出码 3 跳过，不浪费机时。通过后跑 301 条测试集 + 213 条训练池早批
（与 Tev1-4B / Qwen-zsp 相同的清单），并导出同构的 s1_qzslp.jsonl（variant = qzslp）供统一校准评估。

零云端 API 费用（只走本地 Ollama，httpx trust_env=False 绕过代理）。既有断点只追加、不覆盖。

用法：
  python exp_iter14b_qwen_logprobs.py [--splits test,pool_early] [--threads 0] [--skip-smoke]
"""
import argparse
import json
import math
import os
import sys
import time

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg  # noqa: E402
import exp_iter11_phmsa_pilot as m  # noqa: E402
import exp_iter11b_qwen as q11b  # noqa: E402

MODEL, OUT, K = cfg.M_GEN_4B, m.OUT, m.K
LETTERS = "ABCDEFGH"
MODE = "zslp"
GATE = os.path.join(OUT, "iter14b_qwen_logprobs_gate.json")
FLOOR_PAD = 2.0


def _walk(o, path=""):
    if isinstance(o, dict):
        yield path, o
        for k, v in o.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _walk(v, f"{path}[{i}]")


def first_position(j):
    """→ (首 token 文本, {字母: logprob}, top-20 概率质量, top-20 里出现的字母数)；接口不返回 logprobs 时返回 None。"""
    tops = sorted(((p, o["top_logprobs"]) for p, o in _walk(j) if isinstance(o.get("top_logprobs"), list) and o["top_logprobs"]))
    if not tops:
        return None
    pairs = {str(e.get("token")): float(e.get("logprob")) for e in tops[0][1] if isinstance(e, dict) and "token" in e and "logprob" in e}
    if not pairs:
        return None
    lp = {}
    for tok, v in pairs.items():
        key = tok.strip().strip("*`").strip().upper()
        if len(key) == 1 and key in LETTERS:
            lp[key] = max(lp.get(key, -np.inf), v)
    floor = min(pairs.values()) - FLOOR_PAD
    vec = np.array([lp.get(L, floor) for L in LETTERS])
    content = str((j.get("message") or {}).get("content", ""))
    return content, dict(zip(LETTERS, vec.tolist())), float(min(1.0, sum(math.exp(v) for v in pairs.values()))), len(lp)


def build_prompt(state):
    head, _ = q11b._prefix(m.questions())
    mapping = ", ".join(f"{LETTERS[i]}={m.SHORT[i]}" for i in range(K))
    return (head + "Incident report: " + state +
            "\n\nWhat is the root cause category of this incident? Answer with EXACTLY ONE letter (" + mapping +
            "). No explanation, no punctuation, just the letter.\nAnswer:")


def ask(client, state, threads):
    opts = {"num_predict": 1, "temperature": 0.0}
    if threads:
        opts["num_thread"] = threads
    r = client.post(f"{cfg.OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": [{"role": "user", "content": build_prompt(state)}], "think": False, "stream": False,
        "logprobs": True, "top_logprobs": 20, "options": opts})
    r.raise_for_status()
    return r.json()


def record(client, row, threads):
    rec = {"sample_id": row.sample_id, "mode": MODE, "model": MODEL, "split": row.split}
    t = time.time()
    for attempt in range(3):
        try:
            j = ask(client, row.state, threads)
            fp = first_position(j)
            rec.update(raw_text=str((j.get("message") or {}).get("content", ""))[:40], input_tokens=j.get("prompt_eval_count"),
                       output_tokens=j.get("eval_count"), done_reason=j.get("done_reason"),
                       top_logprobs_path=[p for p, o in _walk(j) if isinstance(o.get("top_logprobs"), list)][:1],
                       latency_s=round(time.time() - t, 2))
            rec.pop("error", None)
            if fp is None:
                rec["error"] = "no_logprobs_in_response"
                rec["resp_keys"] = list(j.keys())[:20]
            else:
                rec.update(first_token=fp[0], letter_logprobs=fp[1], top20_mass=fp[2], n_letters_in_top20=fp[3])
            return rec
        except Exception as e:  # noqa: BLE001
            rec.update(error=repr(e)[:200], latency_s=round(time.time() - t, 2))
            time.sleep(15 * (attempt + 1))
    return rec


def valid(path):
    out = {}
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if not r.get("error"):
                out[r["sample_id"]] = r
    return out


def unload(client):
    for name in (cfg.M_S1_LARGE, cfg.M_S1_SMALL):
        try:
            client.post(f"{cfg.OLLAMA_BASE}/api/generate", json={"model": name, "keep_alive": 0}, timeout=120)
        except Exception:  # noqa: BLE001
            pass


def smoke(client, frame, threads):
    sel = frame[frame.split == "test"].sample(5, random_state=cfg.GLOBAL_SEED)
    recs = [record(client, row, threads) for _, row in sel.iterrows()]
    ok = [r for r in recs if not r.get("error")]
    letters = [r["n_letters_in_top20"] for r in ok]
    reasons = []
    if len(ok) < 4:
        reasons.append(f"仅 {len(ok)}/5 返回 logprobs（错误：{[r.get('error') for r in recs if r.get('error')]}）")
    if sum(x >= 4 for x in letters) < 3:
        reasons.append(f"top-20 中类别字母数不足：{letters}")
    gate = {"pass": not reasons, "reasons": reasons, "n_ok": len(ok), "n_letters_in_top20": letters,
            "top20_mass_mean": float(np.mean([r["top20_mass"] for r in ok])) if ok else None,
            "resp_keys": next((r.get("resp_keys") for r in recs if r.get("resp_keys")), None),
            "path": next((r.get("top_logprobs_path") for r in ok), None), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(gate, open(GATE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[iter14b|冒烟] " + json.dumps(gate, ensure_ascii=False), flush=True)
    return gate["pass"]


def export():
    recs = {}
    for suffix in ("", "_pool"):
        recs.update(valid(os.path.join(OUT, f"qwen_{MODE}{suffix}.jsonl")))
    n_ok = 0
    with open(os.path.join(OUT, f"s1_q{MODE}.jsonl"), "w", encoding="utf-8") as f:
        for s in sorted(recs):
            r = recs[s]
            p = np.array([r["letter_logprobs"][L] for L in LETTERS])
            p = np.exp(p - p.max())
            p = p / p.sum()
            f.write(json.dumps({"sample_id": s, "variant": f"q{MODE}", "model": MODEL, "latency_s": r.get("latency_s"),
                                "answers": {"cause_category": {"type": "choice", "choice": m.CLASSES[int(p.argmax())],
                                                               "probabilities": {c: float(v) for c, v in zip(m.CLASSES, p)}}}},
                               ensure_ascii=False) + "\n")
            n_ok += 1
    print(f"[export] qwen_{MODE}: {len(recs)} 条记录（{n_ok} 条有效）→ s1_q{MODE}.jsonl", flush=True)
    return n_ok


def main(splits, threads, skip_smoke):
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    with httpx.Client(trust_env=False, timeout=900) as client:
        unload(client)
        time.sleep(10)
        if not skip_smoke and not smoke(client, frame, threads):
            print("ITER14B_SKIPPED 冒烟未通过（止损门）", flush=True)
            return 3
        for split in splits:
            if split == "test":
                sel, suffix = frame[frame.split == "test"], ""
            else:
                pool = frame[frame.split == "pool"]
                sel, suffix = pool[pool.sample_id.isin(q11b.early_pool_ids(pool))].sort_values("sample_id"), "_pool"
            path = os.path.join(OUT, f"qwen_{MODE}{suffix}.jsonl")
            done = set(valid(path))
            todo = sel[~sel.sample_id.isin(done)]
            print(f"[qwen|{MODE}|{split}] total={len(sel)} done={len(done)} todo={len(todo)}", flush=True)
            t0 = time.time()
            with open(path, "a", encoding="utf-8") as f:
                for k, (_, row) in enumerate(todo.iterrows()):
                    rec = record(client, row, threads)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    if (k + 1) % 10 == 0 or k + 1 == len(todo):
                        print(f"[qwen|{MODE}|{split}] {k + 1}/{len(todo)} last={rec.get('latency_s')}s "
                              f"letters={rec.get('n_letters_in_top20')} mass={rec.get('top20_mass')} "
                              f"ETA={(time.time() - t0) / (k + 1) * (len(todo) - k - 1) / 60:.0f}m err={rec.get('error')}", flush=True)
    export()
    print("ITER14B_DONE", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="test,pool_early")
    ap.add_argument("--threads", type=int, default=0, help="Ollama num_thread；0 = 默认（全部核心）")
    ap.add_argument("--skip-smoke", action="store_true")
    a = ap.parse_args()
    print("EXIT=0" if main([x.strip() for x in a.splits.split(",") if x.strip()], a.threads, a.skip_smoke) == 0 else "EXIT=3")
