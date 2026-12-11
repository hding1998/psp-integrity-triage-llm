# -*- coding: utf-8 -*-
"""路径 2 小试（迭代实验 11b）：同底座生成式对照 qwen3.5:4b（PHMSA 自由长文本，零 API 费用）。

与 Tev1 的 choice 问题使用完全相同的任务指令与类别定义；类别以短代码输出（避免长标签被 token 上限截断）。
模式：
  zsf  零样本，只输出一个类别代码（num_predict=8）
  zsp  零样本，输出 8 类概率 JSON（num_predict=160；解析失败按均匀概率进入 Bayes 决策，并单独报告解析率）
  fsf  少样本：与 Tev1 的 fs8 变体相同的 8 条带标签示例（只来自训练池），只输出一个类别代码
内存提示：须在 1f（tev1:latest 4B）结束后再运行，否则 4B 模型加载会挤占内存。

用法：
  python exp_iter11b_qwen.py run --modes zsf,zsp,fsf [--n 301]
  python exp_iter11b_qwen.py analyse
产出：runs/pilot_phmsa/qwen_{mode}.jsonl、pilot_qwen_metrics.csv
"""
import argparse
import json
import os
import re
import sys
import time

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg  # noqa: E402
import exp_iter11_phmsa_pilot as m  # noqa: E402
from client_ollama import parse_label_from_text  # noqa: E402

MODEL = cfg.M_GEN_4B
OUT = m.OUT
K = m.K


def _prefix(q):
    main = q["cause_category"]
    crit = "\n".join(f"- {m.SHORT[i]} ({c}): {main['criteria'][c]}" for i, c in enumerate(m.CLASSES))
    return (f"You are a senior pipeline-safety decision analyst.\nTask: {main['instructions']}\n\n"
            f"Label definitions:\n{crit}\n\n"), ", ".join(m.SHORT)


def build_prompt(state, shots=None):
    head, labels = _prefix(m.questions())
    body = (shots + "\n\n" if shots else "") + "Incident report: " + state
    return head + body


def _shots(pool):
    """与 Tev1 的 fs8 变体相同的 8 条示例（每类 1 条，只来自训练池），但答案用短代码，与输出要求一致。"""
    ex = pool.groupby("y", group_keys=False).apply(lambda g: g.sample(1, random_state=cfg.GLOBAL_SEED))
    return "\n".join(f"Example {i + 1}: report: {' '.join(str(x).split()[:60])} -> code: {m.SHORT[int(y)]}"
                     for i, (x, y) in enumerate(zip(ex.state, ex.y)))


def _valid_records(path):
    latest = {}
    for l in open(path, encoding="utf-8"):
        if not l.strip():
            continue
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if not r.get("error"):
            latest[r["sample_id"]] = r
    return latest


def early_pool_ids(pool):
    """与 exp_iter11c_tev1_4b._build_queue(scope="test_plus_early") 的训练池部分完全相同的 213 条（覆盖 n<=100 全部训练格）。"""
    s42 = set(m._sub(pool, 100, 42).sample_id)
    other = set()
    for sd in m.SEEDS:
        if sd != 42:
            other |= set(m._sub(pool, 100, sd).sample_id)
    return s42 | (other - s42)


def run(modes, n, split="test", dry_run=False):
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    shots = _shots(frame[frame.split == "pool"])
    if split == "pool_early":
        sel = frame[frame.sample_id.isin(early_pool_ids(frame[frame.split == "pool"]))].sort_values("sample_id")
        suffix = "_pool"
    else:
        sel = frame[frame.split == "test"].head(n)
        suffix = ""
    q = m.questions()
    _, labels = _prefix(q)
    if dry_run:
        print(f"[qwen] dry-run split={split}: n={len(sel)} split_counts={sel.split.value_counts().to_dict()}", flush=True)
        return
    with httpx.Client(trust_env=False, timeout=900) as c:
        try:        # 1f 刚结束时 tev1:latest 仍在显存/内存里（keep_alive 默认 5 分钟），先卸载腾出内存
            c.post(f"{cfg.OLLAMA_BASE}/api/generate", json={"model": cfg.M_S1_LARGE, "keep_alive": 0}, timeout=120).raise_for_status()
            print(f"[qwen] unloaded {cfg.M_S1_LARGE}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[qwen] unload {cfg.M_S1_LARGE} failed (continuing): {e!r}"[:200], flush=True)
        for mode in modes:
            path = os.path.join(OUT, f"qwen_{mode}{suffix}.jsonl")
            done = set()
            if os.path.exists(path):
                done = set(_valid_records(path))
            todo = sel[~sel.sample_id.isin(done)]
            print(f"[qwen|{mode}|{split}] total={len(sel)} done={len(done)} todo={len(todo)}", flush=True)
            with open(path, "a", encoding="utf-8") as f:
                for k, (_, row) in enumerate(todo.iterrows()):
                    if mode == "zsp":
                        text = (build_prompt(row.state) +
                                "\n\nEstimate the probability that each cause category is the root cause. Answer with ONLY a JSON "
                                "object that maps each of these codes to a probability between 0 and 1: " + labels +
                                ". The probabilities must sum to 1. Example format: {\"" + m.SHORT[0] + "\": 0.1, \"" + m.SHORT[1] + "\": 0.9}.")
                        npred = 160
                    else:
                        text = build_prompt(row.state, shots if mode == "fsf" else None) + \
                            "\n\nWhat is the root cause category of this incident? Answer with EXACTLY ONE code from: " + labels + \
                            ". No explanation, no punctuation, just the code.\nCode:"
                        npred = 8
                    rec = {"sample_id": row.sample_id, "mode": mode, "model": MODEL, "split": row.split}
                    t = time.time()
                    for attempt in range(3):      # 偶发超时/首次加载失败：退避重试，仍失败才记 error
                        try:
                            r = c.post(f"{cfg.OLLAMA_BASE}/api/chat", json={
                                "model": MODEL, "messages": [{"role": "user", "content": text}], "think": False, "stream": False,
                                "options": {"num_predict": npred, "temperature": 0.0}})
                            r.raise_for_status()
                            j = r.json()
                            rec.update(raw_text=(j.get("message") or {}).get("content", ""),
                                       input_tokens=j.get("prompt_eval_count"), output_tokens=j.get("eval_count"),
                                       done_reason=j.get("done_reason"), latency_s=round(time.time() - t, 2))
                            rec.pop("error", None)
                            break
                        except Exception as e:  # noqa: BLE001
                            rec.update(error=repr(e)[:200], latency_s=round(time.time() - t, 2))
                            time.sleep(15 * (attempt + 1))
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    if (k + 1) % 20 == 0 or k + 1 == len(todo):
                        print(f"[qwen|{mode}|{split}] {k + 1}/{len(todo)} last={rec.get('latency_s')}s err={rec.get('error')}", flush=True)
    print("QWEN_DONE", flush=True)


def parse_probs(text):
    if not text:
        return None
    s = text.find("{")
    e = text.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        d = json.loads(text[s:e + 1])
    except ValueError:
        return None
    p = np.zeros(K)
    for k, v in d.items():
        key = str(k).strip().upper()
        if key in m.SHORT:
            try:
                p[m.SHORT.index(key)] = max(0.0, float(v))
            except (TypeError, ValueError):
                return None
    return p if p.sum() > 0 else None


def analyse():
    frame = pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str}).set_index("sample_id")
    C = m.cost_matrix()
    _, labels = _prefix(m.questions())
    rows, common = [], None
    for mode in ("zsf", "zsp", "fsf"):
        path = os.path.join(OUT, f"qwen_{mode}.jsonl")
        if not os.path.exists(path):
            continue
        recs = _valid_records(path)
        ids = sorted(recs)
        y = frame.loc[ids].y.to_numpy(int)
        if mode == "zsp":
            parsed = [parse_probs(recs[s].get("raw_text")) for s in ids]
            ok = np.array([p is not None for p in parsed])
            P = np.array([p / p.sum() if p is not None else np.full(K, 1.0 / K) for p in parsed])
            rows.append({"mode": mode, "n": len(ids), "parse_ok_rate": ok.mean(), "n_parse_fail": int((~ok).sum()),
                         "latency_s_median": float(np.median([recs[s].get("latency_s", np.nan) for s in ids])),
                         "output_tokens_median": float(np.median([recs[s].get("output_tokens") or np.nan for s in ids])),
                         "acc_parse_ok_only": float((np.argmax(P[ok], 1) == y[ok]).mean()) if ok.any() else np.nan,
                         "cost_parse_ok_only": m.metrics(y[ok], P[ok], C)["cost"] if ok.any() else np.nan,
                         "cost_parse_fail_as_worst": float((C[y].max(1) * (~ok)).sum() / C.max() / max((~ok).sum(), 1)) if (~ok).any() else 0.0,
                         **m.metrics(y, P, C)})
            common = ids if common is None else sorted(set(common) & set(ids))
            continue
        preds = []
        for s in ids:
            lab = parse_label_from_text(recs[s].get("raw_text") or "", m.SHORT)
            preds.append(m.SHORT.index(lab) if lab else -1)
        preds = np.array(preds)
        ok = preds >= 0
        P = np.full((len(ids), K), 1e-6)
        P[np.arange(len(ids))[ok], preds[ok]] = 1.0
        rows.append({"mode": mode, "n": len(ids), "parse_ok_rate": ok.mean(), "n_parse_fail": int((~ok).sum()),
                     "latency_s_median": float(np.median([recs[s].get("latency_s", np.nan) for s in ids])),
                     "output_tokens_median": float(np.median([recs[s].get("output_tokens") or np.nan for s in ids])),
                     "acc_parse_ok_only": float((preds[ok] == y[ok]).mean()) if ok.any() else np.nan,
                     "cost_parse_ok_only": m.metrics(y[ok], P[ok], C)["cost"] if ok.any() else np.nan,
                     "cost_parse_fail_as_worst": float((C[y].max(1) * (~ok)).sum() / C.max() / max((~ok).sum(), 1)) if (~ok).any() else 0.0,
                     **m.metrics(y, P, C)})
    df = pd.DataFrame(rows)
    if common:
        df["n_common_all_modes"] = len(common)
    df.to_csv(os.path.join(OUT, "pilot_qwen_metrics.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))
    print("note: label modes enter the cost metric as one-hot probabilities (no Bayes reweighting possible); "
          "parse failures fall back to uniform probabilities and are counted in every metric.")


def export_s1():
    """把 Qwen 输出转成与 s1_*.jsonl 同构的 s1_q{mode}.jsonl（硬标签 → one-hot 概率），
    供 exp_iter11_phmsa_pilot.py eval --variant qzsp 等使用，使 Qwen 走同一套校准 + Bayes 决策评估。"""
    for mode in ("zsf", "zsp", "fsf"):
        recs = {}      # 测试集记录在前，训练池补跑记录（qwen_{mode}_pool.jsonl）在后
        for suffix in ("", "_pool"):
            path = os.path.join(OUT, f"qwen_{mode}{suffix}.jsonl")
            if os.path.exists(path):
                recs.update(_valid_records(path))
        if not recs:
            continue
        n_ok = 0
        with open(os.path.join(OUT, f"s1_q{mode}.jsonl"), "w", encoding="utf-8") as f:
            for s in sorted(recs):
                r = recs[s]
                if mode == "zsp":
                    p = parse_probs(r.get("raw_text"))
                else:
                    lab = parse_label_from_text(r.get("raw_text") or "", m.SHORT)
                    p = np.zeros(K)
                    if lab:
                        p[m.SHORT.index(lab)] = 1.0
                rec = {"sample_id": s, "variant": f"q{mode}", "model": r.get("model"), "latency_s": r.get("latency_s")}
                if p is None or p.sum() <= 0:
                    rec["error"] = "parse_fail"
                else:
                    p = p / p.sum()
                    rec["answers"] = {"cause_category": {"type": "choice", "choice": m.CLASSES[int(p.argmax())],
                                                         "probabilities": {c: float(v) for c, v in zip(m.CLASSES, p)}}}
                    n_ok += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[export] qwen_{mode}: {len(recs)} records, {n_ok} parsed -> s1_q{mode}.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse", "export"])
    ap.add_argument("--modes", default="zsf,zsp,fsf")
    ap.add_argument("--n", type=int, default=301)
    ap.add_argument("--split", choices=["test", "pool_early"], default="test",
                    help="pool_early：只补跑与 Tev1-4B 对照相同的 213 条训练池样本，写入 qwen_{mode}_pool.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        run([x.strip() for x in a.modes.split(",") if x.strip()], a.n, a.split, a.dry_run)
    elif a.cmd == "export":
        export_s1()
    else:
        analyse()
    print("EXIT=0")
