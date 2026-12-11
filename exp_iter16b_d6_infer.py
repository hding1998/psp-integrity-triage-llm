# -*- coding: utf-8 -*-
"""D6 正式推理（exp_iter16b）：OSHA 能源行业事故叙述 · 8 类事件机制。全本地 Ollama，零云端 API。

模型矩阵（项目组 2026-12-09 批准）：
  tev1  Tev1-4B（tev1:latest）：/v1/systemone，只发 1 个 8 分类主问（不绑概念 / 评分问）；test 200 + pool 151
  zslp  Qwen3.5-4B 原生首 token logprobs（logprobs=True, top_logprobs=20, num_predict=1）；test 200 + pool 151（先 5 条冒烟门）
  zsp   Qwen3.5B-4B 口述 JSON 概率（num_predict=160）；test 200 + pool 151
  zsf   Qwen3.5-4B 硬标签（num_predict=8）；仅 test 200
提示词：Tev1 与 Qwen 使用完全相同的任务说明与类别定义（OTHER 与 THERMAL_CHEM_EXPOSURE 的范围按审批口径写明）。
断点续传：JSONL 只追加；已完成的 = 最新一条记录无 error 且概率可解析；测试集排在训练池之前。
模型切换前先卸载其它模型（keep_alive=0），同一时刻只驻留一个模型；本脚本必须在前序任务全部结束后单独运行（延迟才纯净）。

用法：
  python exp_iter16b_d6_infer.py run [--models tev1,zslp,zsp,zsf] [--skip-smoke]
  python exp_iter16b_d6_infer.py run --dry-run                       # 只打印清单与提示词，不调用 Ollama
  python exp_iter16b_d6_infer.py latency [--n 30]                    # 30 条分层样本的纯净延迟（3 次预热后逐条计时）
产出：runs/dataset_d6/{tev1_s1q.jsonl, qwen_zslp.jsonl, qwen_zsp.jsonl, qwen_zsf.jsonl, iter16b_smoke_gate.json, iter16_latency.csv}
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["PYTHONIOENCODING"] = "utf-8"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as cfg  # noqa: E402
import exp_iter16_d6_core as c  # noqa: E402
import exp_iter14b_qwen_logprobs as q14  # noqa: E402  只复用 first_position（解析 logprobs），不触发推理
from client_ollama import parse_label_from_text  # noqa: E402

K, CLASSES, SHORT, DIR = c.K, c.CLASSES, c.SHORT, c.DIR
LETTERS = "ABCDEFGH"
QMAIN = "mechanism_category"
MODELS = {"tev1": cfg.M_S1_LARGE, "zslp": cfg.M_GEN_4B, "zsp": cfg.M_GEN_4B, "zsf": cfg.M_GEN_4B}
ORDER = ("tev1", "zslp", "zsp", "zsf")
PATH = {"tev1": "tev1_s1q.jsonl", "zslp": "qwen_zslp.jsonl", "zsp": "qwen_zsp.jsonl", "zsf": "qwen_zsf.jsonl"}
RESIDENT = (cfg.M_S1_LARGE, cfg.M_S1_SMALL, cfg.M_GEN_4B)
GATE = os.path.join(DIR, "iter16b_smoke_gate.json")
LAT_CALLS = os.path.join(DIR, "iter16_latency_calls.jsonl")      # 纯净延迟重测的逐条记录（与正式推理记录隔离）
NUM_PREDICT = {"zsf": 8, "zsp": 160}

# ---- 类别定义：Tev1 的 choice 准则 = Qwen 提示词里的标签定义（逐字相同）-----------------------------------------------------------------
CRITERIA = {
    "ELECTRIC_EXPOSURE": "Electric shock, electrocution or arc flash from contact with energized equipment, wires or lines (OSHA event code 51*)",
    "FIRE_EXPLOSION": "Fire, explosion, ignition or blast (event code 3*)",
    "THERMAL_CHEM_EXPOSURE": "Exposure to extreme temperatures, heat or cold (event code 53*), or to harmful substances by skin or eye contact, "
                             "inhalation or ingestion (event code 55*)",
    "CAUGHT_COMPRESSED": "Caught in, pinched, squeezed, crushed or compressed by equipment, machinery or objects (event code 64*)",
    "STRUCK_BY": "Struck by a falling, swinging, flying, sliding or rolling object (event code 62*)",
    "FALL_SLIP_TRIP": "Fall, slip or trip, including falls to a lower level and jumps (event code 4*)",
    "TRANSPORT": "Transportation incident involving a vehicle on or off a road (event code 2*)",
    "OTHER": "None of the above: unspecified contact with equipment or objects (event code 60*), striking or being struck by a stationary object "
             "(event code 63*), overexertion and bodily reaction, animal or insect bites, violence, and unclassified events",
}
INSTRUCTIONS = ("What is the injury event mechanism category of this occupational severe injury report from an electric power, natural gas "
                "or oil and gas operation?")


def log(msg):
    print(f"[iter16b] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def questions():
    return {QMAIN: {"type": "choice", "options": list(CLASSES), "criteria": dict(CRITERIA), "instructions": INSTRUCTIONS}}


def prefix():
    return (f"You are a senior energy-industry safety decision analyst.\nTask: {INSTRUCTIONS}\n\nLabel definitions:\n"
            + "\n".join(f"- {SHORT[i]} ({cl}): {CRITERIA[cl]}" for i, cl in enumerate(CLASSES)) + "\n\n"), ", ".join(SHORT)


def build_prompt(state, mode):
    head, labels = prefix()
    body = "Incident report: " + state
    if mode == "zsp":
        return (head + body + "\n\nEstimate the probability that each category is the injury event mechanism. Answer with ONLY a JSON object "
                "that maps each of these codes to a probability between 0 and 1: " + labels + ". The probabilities must sum to 1. "
                "Example format: {\"" + SHORT[0] + "\": 0.1, \"" + SHORT[1] + "\": 0.9}.")
    if mode == "zslp":
        mapping = ", ".join(f"{LETTERS[i]}={SHORT[i]}" for i in range(K))
        return (head + body + "\n\nWhat is the injury event mechanism category of this incident? Answer with EXACTLY ONE letter (" + mapping
                + "). No explanation, no punctuation, just the letter.\nAnswer:")
    return (head + body + "\n\nWhat is the injury event mechanism category of this incident? Answer with EXACTLY ONE code from: " + labels
            + ". No explanation, no punctuation, just the code.\nCode:")


# ---- 解析 ------------------------------------------------------------------------------------------------------------------------------------
def parse_tev1(j):
    ch = ((j.get("answers") or {}).get(QMAIN) or {})
    pr = ch.get("probabilities") or {}
    p = np.array([float(pr.get(cl, np.nan)) for cl in CLASSES])
    if not np.isfinite(p).all() or p.sum() <= 0:
        return None
    return p / p.sum()


def parse_json_probs(text):
    """与 exp_iter11b.parse_probs 同一规则，但用 D6 的短代码；解析失败返回 None。"""
    if not text:
        return None
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        d = json.loads(text[s:e + 1])
    except ValueError:
        return None
    p = np.zeros(K)
    for k, v in d.items():
        key = str(k).strip().upper()
        if key in SHORT:
            try:
                p[SHORT.index(key)] = max(0.0, float(v))
            except (TypeError, ValueError):
                return None
    return p / p.sum() if p.sum() > 0 else None


def _ask(client, url, body):
    r = client.post(url, json=body)
    r.raise_for_status()
    return r.json()


def record(client, row, mode):
    """单条推理 → 记录（含 P；失败时带 error）。"""
    rec = {"sample_id": row.sample_id, "mode": mode, "model": MODELS[mode], "split": row.split}
    t = time.time()
    for attempt in range(3):
        try:
            if mode == "tev1":
                j = _ask(client, f"{cfg.OLLAMA_BASE}/v1/systemone",
                         {"model": MODELS[mode], "state": row.state, "questions": questions()})
            else:
                opts = {"num_predict": 1, "temperature": 0.0} if mode == "zslp" else {"num_predict": NUM_PREDICT[mode], "temperature": 0.0}
                body = {"model": MODELS[mode], "messages": [{"role": "user", "content": build_prompt(row.state, mode)}],
                        "think": False, "stream": False, "options": opts}
                if mode == "zslp":
                    body.update(logprobs=True, top_logprobs=20)
                j = _ask(client, f"{cfg.OLLAMA_BASE}/api/chat", body)
            rec.pop("error", None)                               # 请求成功：清掉上一次重试留下的 error
            if mode == "tev1":
                P = parse_tev1(j)
                rec.update(P=None if P is None else P.tolist(), answers=j.get("answers", {}), usage=j.get("usage"),
                           state_words=len(row.state.split()), n_questions=1, answer_keys=list((j.get("answers") or {}).keys()))
                if P is None:
                    rec["error"] = "no_choice_probabilities"
            else:
                raw = str((j.get("message") or {}).get("content", ""))
                rec.update(raw_text=raw[:300], input_tokens=j.get("prompt_eval_count"), output_tokens=j.get("eval_count"),
                           done_reason=j.get("done_reason"), state_words=len(row.state.split()))
                if mode == "zslp":
                    fp = q14.first_position(j)
                    if fp is None:
                        rec["error"] = "no_logprobs_in_response"
                    else:
                        p = np.exp([fp[1][L] for L in LETTERS])
                        rec.update(P=(p / p.sum()).tolist(), first_token=fp[0], letter_logprobs=fp[1], top20_mass=fp[2],
                                   n_letters_in_top20=fp[3])
                elif mode == "zsp":
                    P = parse_json_probs(raw)
                    rec.update(parse_ok=bool(P is not None), P=None if P is None else P.tolist())
                else:
                    lab = parse_label_from_text(raw, SHORT)
                    rec.update(label=-1 if not lab else SHORT.index(lab))
                    if not lab:
                        rec["error"] = "parse_fail"
            rec["latency_s"] = round(time.time() - t, 2)
            return rec
        except Exception as e:  # noqa: BLE001
            rec.update(error=repr(e)[:200], latency_s=round(time.time() - t, 2))
            time.sleep(15 * (attempt + 1))
    return rec


def ok_record(r):
    if r.get("error"):
        return False
    if r.get("mode") == "zsf":
        return int(r.get("label", -1)) >= 0
    return r.get("P") is not None and len(r["P"]) == K


def valid(path):
    """→ {sample_id: 最新一条有效记录}。"""
    out = {}
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if ok_record(r):
                out[r["sample_id"]] = r
    return out


def queue(mode, test, pool):
    return test if mode == "zsf" else pd.concat([test, pool])


def unload(client, keep):
    for name in RESIDENT:
        if name != keep:
            try:
                client.post(f"{cfg.OLLAMA_BASE}/api/generate", json={"model": name, "keep_alive": 0}, timeout=120)
            except Exception as e:  # noqa: BLE001
                log(f"卸载 {name} 失败（继续）：{e!r}"[:160])


# ---- 冒烟门 ----------------------------------------------------------------------------------------------------------------------------------
def smoke(client, mode, test, f):
    """5 条测试样本；门：≥ 4 条有效，且 Tev1 返回 8 类概率、Qwen top-20 里类别字母数 ≥ 4 的不少于 3 条。冒烟记录直接写入断点。"""
    sel = test.sample(5, random_state=cfg.GLOBAL_SEED)
    recs = [record(client, row, mode) for _, row in sel.iterrows()]
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    f.flush()
    good = [r for r in recs if ok_record(r)]
    reasons = []
    if len(good) < 4:
        reasons.append(f"仅 {len(good)}/5 有效（错误：{[r.get('error') for r in recs if r.get('error')]}）")
    if mode == "zslp":
        letters = [r["n_letters_in_top20"] for r in good]
        if sum(x >= 4 for x in letters) < 3:
            reasons.append(f"top-20 中类别字母数不足：{letters}")
    gate = {"pass": not reasons, "reasons": reasons, "n_ok": len(good), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if mode == "zslp":
        gate.update(n_letters_in_top20=[r["n_letters_in_top20"] for r in good], top20_mass_mean=float(np.mean([r["top20_mass"] for r in good])) if good else None)
    if mode == "tev1":
        gate.update(P=[r["P"] for r in good], usage=[r.get("usage") for r in good], latency_s=[r.get("latency_s") for r in good])
    old = {}
    if os.path.exists(GATE):
        old = json.load(open(GATE, encoding="utf-8"))
    old[mode] = gate
    json.dump(old, open(GATE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log(f"冒烟[{mode}] " + json.dumps(gate, ensure_ascii=False)[:600])
    return gate["pass"]


def run(modes, skip_smoke, dry_run=False):
    test, pool = c.load_frame()
    if dry_run:
        for mode in modes:
            q = queue(mode, test, pool)
            print(f"[dry-run] {mode}: n={len(q)} split={q.split.value_counts().to_dict()} model={MODELS[mode]}")
        print(json.dumps(questions(), ensure_ascii=False, indent=1))
        print("---- Qwen zslp 提示词样例 ----\n" + build_prompt(test.iloc[0].state, "zslp"))
        print("---- Qwen zsp 追加段 ----\n" + build_prompt("", "zsp").rsplit("Incident report: ", 1)[1])
        print("DRY_RUN_OK")
        return 0
    with httpx.Client(trust_env=False, timeout=900) as client:
        for mode in modes:
            unload(client, MODELS[mode])
            time.sleep(10)
            path = os.path.join(DIR, PATH[mode])
            sel = queue(mode, test, pool)
            with open(path, "a", encoding="utf-8") as f:
                gates = json.load(open(GATE, encoding="utf-8")) if os.path.exists(GATE) else {}
                if mode in ("tev1", "zslp") and not skip_smoke and not (gates.get(mode) or {}).get("pass"):
                    if not smoke(client, mode, test, f):
                        log(f"{mode} 冒烟门未通过（止损）：跳过该模型，继续后面的模型")
                        print(f"ITER16B_{mode.upper()}_SMOKE_FAILED", flush=True)
                        continue
                done = valid(path)
                todo = sel[~sel.sample_id.isin(done)]
                print(f"[iter16b|{mode}] total={len(sel)} done={len(done)} todo={len(todo)}", flush=True)
                t0 = time.time()
                for k, (_, row) in enumerate(todo.iterrows()):
                    rec = record(client, row, mode)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    if (k + 1) % 10 == 0 or k + 1 == len(todo):
                        print(f"[iter16b|{mode}] {k + 1}/{len(todo)} last={rec.get('latency_s')}s "
                              f"ETA={(time.time() - t0) / (k + 1) * (len(todo) - k - 1) / 60:.0f}m err={rec.get('error')} "
                              f"cum={(time.time() - t0) / 60:.0f}m", flush=True)
            have = valid(path)
            by = sel.assign(ok=sel.sample_id.isin(have)).groupby("split").ok.agg(["sum", "size"])
            log(f"{mode} 完成：有效记录 {by.to_dict('index')} | 中位延迟 {np.nanmedian([r.get('latency_s', np.nan) for r in have.values()]):.1f}s")
    print("ITER16B_DONE", flush=True)
    return 0


# ---- 纯净延迟 --------------------------------------------------------------------------------------------------------------------------------
LAT_META = {
    "tev1_s1q": ("Tev1-4B 单主问", f"{cfg.M_S1_LARGE}，/v1/systemone，仅 1 个 8 分类主问", "4.3B", "Q8_0"),
    "qzslp": ("Qwen3.5-4B zslp", f"{cfg.M_GEN_4B}，/api/chat，logprobs top-20，num_predict=1", "4.7B", "Q4"),
    "qzsp": ("Qwen3.5-4B zsp", f"{cfg.M_GEN_4B}，/api/chat，think=False，num_predict={NUM_PREDICT['zsp']}，JSON 概率", "4.7B", "Q4"),
    "qzsf": ("Qwen3.5-4B zsf", f"{cfg.M_GEN_4B}，/api/chat，think=False，num_predict=8", "4.7B", "Q4"),
    "tfidf": ("TF-IDF+LR (n=151)", "sklearn 稀疏逻辑回归（词 + 字符 n-gram）", "-", "-"),
    "minilm": ("MiniLM+LR (n=151)", "all-MiniLM-L6-v2 冻结编码 + 逻辑回归", "22M", "fp32"),
}


def _strat(d, n, seed):
    return d.groupby("y", group_keys=False).apply(lambda g: g.sample(max(1, min(len(g), round(n * len(g) / len(d)))), random_state=seed))


def _lat_row(key, lat, tin, tout):
    lat = np.asarray(lat, float)
    return {"key": key, "model": LAT_META[key][0], "what": LAT_META[key][1], "params": LAT_META[key][2], "quant": LAT_META[key][3],
            "threads": "Ollama 默认" if key.startswith(("tev1", "q")) else "单线程", "n_calls": int(len(lat)),
            "latency_median_s": float(np.median(lat)), "latency_mean_s": float(lat.mean()), "latency_p90_s": float(np.quantile(lat, 0.9)),
            "latency_min_s": float(lat.min()), "latency_max_s": float(lat.max()),
            "input_tokens_mean": float(np.mean(tin)) if len(tin) and np.isfinite(tin).all() else np.nan,
            "output_tokens_mean": float(np.mean(tout)) if len(tout) and np.isfinite(tout).all() else np.nan}


def latency(n):
    test, pool = c.load_frame()
    sel = _strat(test, n, cfg.GLOBAL_SEED)
    rows, t0 = [], time.time()
    with httpx.Client(trust_env=False, timeout=900) as client:
        for mode, key in (("tev1", "tev1_s1q"), ("zslp", "qzslp"), ("zsp", "qzsp"), ("zsf", "qzsf")):
            path = os.path.join(DIR, PATH[mode])
            if not os.path.exists(path):
                log(f"延迟：{mode} 尚无推理记录，跳过")
                continue
            n_official = sum(1 for _ in open(path, encoding="utf-8"))      # 延迟重测只写独立文件，不动正式推理记录
            unload(client, MODELS[mode])
            time.sleep(10)
            for _, row in sel.head(3).iterrows():                # 预热（含首次加载），不计时
                record(client, row, mode)
            lat, tin, tout = [], [], []
            with open(LAT_CALLS, "a", encoding="utf-8") as f:
                for _, row in sel.iterrows():
                    r = record(client, row, mode)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if ok_record(r):
                        lat.append(r["latency_s"])
                        u = r.get("usage") or {}
                        tin.append(u.get("input_tokens", r.get("input_tokens", np.nan)))
                        tout.append(u.get("output_tokens", r.get("output_tokens", np.nan)))
            n_off = sum(1 for _ in open(path, encoding="utf-8"))
            assert n_off == n_official, "延迟重测不应改动正式推理记录"
            rows.append(_lat_row(key, lat, tin, tout))
            log(f"延迟 {key}: median {rows[-1]['latency_median_s']:.1f}s p90 {rows[-1]['latency_p90_s']:.1f}s（{len(lat)} 条，{time.time() - t0:.0f} s）")
    # ---- 文本模型：同一批样本、逐条计时（含向量化 / 编码；前 3 次预热不计时）
    feats = c.build_features(test, pool)
    tpos = {s: i for i, s in enumerate(test.sample_id)}
    states = sel.state.tolist()
    w, cw = c.fit_tfidf(pool)
    Xp, _ = feats["tfidf"]
    lr = c.m.fit_lr(Xp, pool.y.to_numpy(int))
    lat = []
    for i, s in enumerate(states):
        t = time.time()
        lr.predict_proba(c._tfidf_X(w, cw, [s]))
        if i >= 3:
            lat.append(time.time() - t)
    rows.append(_lat_row("tfidf", lat, [], []))
    log(f"延迟 tfidf: median {rows[-1]['latency_median_s']:.4f}s p90 {rows[-1]['latency_p90_s']:.4f}s")
    Xp, _ = feats["minilm"]
    lr = c.m.fit_lr(Xp, pool.y.to_numpy(int))
    model = c._minilm_model()
    lat = []
    for i, s in enumerate(states):
        t = time.time()
        lr.predict_proba(c._embed(model, [s], batch_size=1))
        if i >= 3:
            lat.append(time.time() - t)
    rows.append(_lat_row("minilm", lat, [], []))
    log(f"延迟 minilm: median {rows[-1]['latency_median_s']:.4f}s p90 {rows[-1]['latency_p90_s']:.4f}s")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DIR, "iter16_latency.csv"), index=False)
    print(out[["key", "model", "n_calls", "latency_median_s", "latency_p90_s", "input_tokens_mean", "output_tokens_mean"]].to_string(index=False))
    print("LATENCY_DONE", flush=True)
    return 0


# ---- 自检（不调用 Ollama）-----------------------------------------------------------------------------------------------------------------------
def selfcheck():
    assert np.allclose(parse_tev1({"answers": {QMAIN: {"probabilities": {cl: 1.0 for cl in CLASSES}}}}), 1.0 / K)
    assert parse_tev1({"answers": {QMAIN: {"probabilities": {CLASSES[0]: 1.0}}}}) is None          # 8 类不全 → 无效
    p = parse_json_probs('Sure. {"ELEC": 0.2, "FIRE": 0.8} done')
    assert abs(p[0] - 0.2) < 1e-12 and abs(p[1] - 0.8) < 1e-12
    assert parse_json_probs("no json") is None and parse_json_probs('{"XXX": 1.0}') is None
    fp = q14.first_position({"message": {"content": "B"}, "x": [{"top_logprobs": [
        {"token": " B", "logprob": -0.2}, {"token": "A", "logprob": -2.0}]}]})
    assert fp[0] == "B" and fp[3] == 2 and abs(fp[1]["B"] + 0.2) < 1e-12 and abs(fp[1]["C"] + 4.0) < 1e-12   # 缺失字母 = min − 2
    r = {"sample_id": "a", "mode": "zsf", "label": 2}
    assert ok_record(r) and not ok_record({**r, "label": -1})
    assert not ok_record({"sample_id": "a", "mode": "zsp", "P": None, "parse_ok": False})
    assert ok_record({"sample_id": "a", "mode": "tev1", "P": [0.1] * K}) and not ok_record({"sample_id": "a", "mode": "tev1", "P": [0.1] * K, "error": "x"})
    import tempfile
    with tempfile.TemporaryDirectory() as d:                      # 断点：无效行不算完成
        pth = os.path.join(d, "x.jsonl")
        open(pth, "w", encoding="utf-8").write(json.dumps({"sample_id": "a", "mode": "zsf", "label": -1, "error": "parse_fail"}) + "\n"
                                              + '{"sample_id": "b"\n' + json.dumps({"sample_id": "b", "mode": "zsf", "label": 1}) + "\n")
        assert set(valid(pth)) == {"b"}
    global _ask
    test, pool = c.load_frame()
    row, real_ask, cur = test.iloc[0], _ask, {}
    _ask = lambda client, url, body: cur["j"]                       # 用假响应把四个模型的 record() 各走一遍
    try:
        probs = {cl: (0.5 if cl == CLASSES[1] else 0.5 / (K - 1)) for cl in CLASSES}
        cur["j"] = {"answers": {QMAIN: {"probabilities": probs, "choice": CLASSES[1]}}, "usage": {"input_tokens": 120, "output_tokens": 0}}
        rec = record(None, row, "tev1")
        assert ok_record(rec) and len(rec["P"]) == K and abs(sum(rec["P"]) - 1.0) < 1e-12 and "error" not in rec, rec
        assert rec["n_questions"] == 1 and rec["sample_id"] == row.sample_id and rec["latency_s"] >= 0
        cur["j"] = {"answers": {QMAIN: {"probabilities": {CLASSES[0]: 1.0}}}}
        rec = record(None, row, "tev1")
        assert not ok_record(rec) and rec["P"] is None and rec["error"] == "no_choice_probabilities"
        cur["j"] = {"message": {"content": "B"}, "x": [{"top_logprobs": [{"token": " B", "logprob": -0.2}, {"token": "A", "logprob": -2.0}]}],
                    "prompt_eval_count": 200, "eval_count": 1}
        rec = record(None, row, "zslp")
        assert ok_record(rec) and rec["P"][1] > 0.7 and rec["first_token"] == "B", rec
        cur["j"] = {"message": {"content": '{"ELEC": 0.25, "FIRE": 0.75}'}, "prompt_eval_count": 200, "eval_count": 12}
        rec = record(None, row, "zsp")
        assert ok_record(rec) and rec["parse_ok"] and abs(rec["P"][1] - 0.75) < 1e-12, rec
        cur["j"] = {"message": {"content": ' FIRE'}, "prompt_eval_count": 200, "eval_count": 2}
        rec = record(None, row, "zsf")
        assert ok_record(rec) and rec["label"] == 1, rec
        cur["j"] = {"message": {"content": 'not a code'}, "prompt_eval_count": 200, "eval_count": 8}
        rec = record(None, row, "zsf")
        assert not ok_record(rec) and rec["label"] == -1 and rec["error"] == "parse_fail"
    finally:
        _ask = real_ask
    assert set(LAT_META) == {"tev1_s1q", "qzslp", "qzsp", "qzsf", "tfidf", "minilm"} and os.path.basename(LAT_CALLS) == "iter16_latency_calls.jsonl"
    head, _ = prefix()
    assert all(CRITERIA[cl] in head for cl in CLASSES) and set(questions()[QMAIN]["criteria"]) == set(CLASSES)
    assert questions()[QMAIN]["options"] == CLASSES and len(questions()) == 1
    for mode in ORDER:                                           # 清单：测试集在前；zsf 只有测试集
        q = queue(mode, test, pool)
        assert (q.split.iloc[:len(test)] == "test").all() and len(q) == (len(test) if mode == "zsf" else len(test) + len(pool))
    print("SELFCHECK_OK", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "latency", "selfcheck"])
    ap.add_argument("--models", default=",".join(ORDER))
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if a.cmd == "selfcheck":
        selfcheck()
        rc = 0
    else:
        rc = run([x.strip() for x in a.models.split(",") if x.strip()], a.skip_smoke, a.dry_run) if a.cmd == "run" else latency(a.n)
    print(f"EXIT={rc}", flush=True)
