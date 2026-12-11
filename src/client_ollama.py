# -*- coding: utf-8 -*-
"""Ollama 本地客户端：/v1/systemone（tev1 System-1）与 /api/chat（qwen3.5 生成式对照）。

工程规范（方案 §1.2/§5.2）：
- httpx.Client(trust_env=False)：本地请求绝不走代理；
- 逐样本只追加 JSONL checkpoint（按 (model, sample_id) 去重，断电秒续）；
- 单次请求打包 1 主 choice + 3~4 概念 noul/score（比拆开单问快 2.3x+）；
- choice 的 criteria 必须是 {选项: 短判据} 对象且必带 instructions（已实机验证）。
"""
import hashlib
import json
import os
import threading
import time

import httpx
import numpy as np

import config as cfg

try:
    import psutil
    _PROC = psutil.Process(os.getpid())
except Exception:  # pragma: no cover
    psutil = None
    _PROC = None


def _rss_mb() -> float:
    """统计本进程 + 本地 Ollama 推理进程总 RSS（真实边缘端内存占用）。"""
    if psutil is None:
        return 0.0
    total = 0.0
    try:
        total += _PROC.memory_info().rss / 1e6
        for p in psutil.process_iter(["name", "memory_info"]):
            nm = (p.info.get("name") or "").lower()
            if "ollama" in nm and p.info.get("memory_info"):
                total += p.info["memory_info"].rss / 1e6
    except Exception:
        pass
    return total


# ------------------------------------------------------------------ JSONL 断点续传
class ServiceOutage(RuntimeError):
    """连续多条调用失败：判定为本地/云端服务中断而非样本问题，中止本轮以保护后续样本。"""


class OutageGuard:
    """连续失败计数器：达到阈值抛 ServiceOutage，避免服务中断期间把成批样本刷成失败记录。
    rec=None（命中缓存）不计入；有 error 的记录计一次连续失败，成功则清零。"""

    def __init__(self, limit: int = cfg.ABORT_AFTER_CONSECUTIVE_ERRORS):
        self.limit = limit
        self.n = 0

    def update(self, rec) -> None:
        if rec is None:
            return
        self.n = self.n + 1 if rec.get("error") else 0
        if self.n >= self.limit:
            raise ServiceOutage(f"连续 {self.n} 次调用失败，最后错误：{rec.get('error')}")


def run_with_outage_retry(fn, attempts: int = cfg.OUTAGE_RETRY_ATTEMPTS, wait_s: int = cfg.OUTAGE_WAIT_S):
    """服务中断后按固定间隔从断点自动重试（JSONL 中已成功的样本不会重复计算）。"""
    for k in range(attempts):
        try:
            return fn()
        except ServiceOutage as e:
            if k == attempts - 1:
                raise
            print(f"[outage] {e}；{wait_s // 60} 分钟后自动从断点续跑"
                  f"（第 {k + 1}/{attempts - 1} 次等待）", flush=True)
            time.sleep(wait_s)


class JsonlCheckpoint:
    """只追加 JSONL；启动时读取已完成 sample_id 集合直接跳过。

    带 error 的记录（重试耗尽、未拿到模型返回）不算完成：同进程内与重启后都会重试，
    防止服务抖动把样本永久标成失败。parse_ok=False 但有模型返回的记录仍算完成
    （那是实验结果本身，如 CoT 预算截断）。"""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._lock = threading.Lock()
        self._done = set()
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # 容忍断电末行半写
                    if not r.get("error"):
                        self._done.add((r.get("model"), r.get("sample_id")))

    def has(self, model: str, sample_id: str) -> bool:
        return (model, sample_id) in self._done

    def append(self, record: dict) -> None:
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
            if not record.get("error"):
                self._done.add((record.get("model"), record.get("sample_id")))


# ------------------------------------------------------------------ 各数据集问题模板（方案 §3.1.2）
def questions_d1():
    return {
        "duration_tier": {
            "type": "choice",
            "options": cfg.D1_CLASSES,
            "criteria": {
                "Rapid_<4h": "Power restored within 4 hours",
                "Extended_4_24h": "Restoration takes 4 to 24 hours",
                "Prolonged_>24h": "Outage lasts over 24 hours, major event",
            },
            "instructions": "Predict the power restoration duration tier from the initial event report only.",
        },
        "is_extreme_weather": {
            "type": "noul",
            "criteria": {"description": "Extreme weather physical damage"},
            "instructions": "Does the event involve hurricane, ice storm, wildfire, severe storm or other damaging weather?",
        },
        "is_physical_infra_damage": {
            "type": "noul",
            "criteria": {"description": "Physical grid infrastructure damage"},
            "instructions": "Is there physical damage to transmission lines or substations, rather than control-center or security alerts only?",
        },
        "is_large_scale_impact": {
            "type": "noul",
            "criteria": {"description": "Regionally major impact scale"},
            "instructions": "Is the lost load or affected customer count regionally major?",
        },
        "restoration_difficulty": {
            "type": "score",
            "criteria": ["Easy", "Moderate", "Hard", "Severe"],
            "instructions": "Rate the expected restoration difficulty.",
        },
    }


def questions_d2():
    return {
        "surge_risk": {
            "type": "choice",
            "options": cfg.D2_CLASSES,
            "criteria": {
                "Stable": "Gas generation stays flat in the next week",
                "Surge_Risk_7d": "Significant gas surge likely within 7 days",
            },
            "instructions": "Will this transformer show an abnormal dissolved-gas surge within the next 7 days?",
        },
        "is_accelerating_trend": {
            "type": "noul",
            "criteria": {"description": "Gas generation accelerating vs baseline"},
            "instructions": "Is the recent 7-day gas growth clearly faster than the 30-day baseline?",
        },
        "is_arcing_or_pd_cue": {
            "type": "noul",
            "criteria": {"description": "Acetylene or hydrogen anomaly"},
            "instructions": "Is acetylene or hydrogen abnormally elevated, suggesting arcing or partial discharge?",
        },
        "is_cellulose_stress": {
            "type": "noul",
            "criteria": {"description": "CO/CO2 cellulose overheating"},
            "instructions": "Do CO/CO2 levels suggest solid insulation (cellulose) overheating stress?",
        },
        "urgency": {
            "type": "score",
            "criteria": ["Normal", "Monitor", "Inspect", "Urgent"],
            "instructions": "Rate the inspection urgency for this transformer.",
        },
    }


def questions_d3():
    return {
        "grid_stability": {
            "type": "choice",
            "options": cfg.D3_CLASSES,
            "criteria": {
                "stable": "The grid stays stable under decentralized control",
                "unstable": "The grid goes unstable under decentralized control",
            },
            "instructions": "Is this 4-node star smart grid stable or unstable under Decentral Smart Grid Control?",
        },
        "is_slow_reaction": {
            "type": "noul",
            "criteria": {"description": "Slow participant reaction times"},
            "instructions": "Are the reaction time constants tau generally large?",
        },
        "is_high_price_elasticity": {
            "type": "noul",
            "criteria": {"description": "High price elasticity oscillation risk"},
            "instructions": "Are the price elasticity coefficients g high enough to risk oscillation?",
        },
        "instability_risk": {
            "type": "score",
            "criteria": ["Low", "Moderate", "High", "Critical"],
            "instructions": "Rate the instability risk of this grid configuration.",
        },
    }


def questions_d0():
    return {
        "fault_class": {
            "type": "choice",
            "options": cfg.D0_CLASSES,
            "criteria": {
                "Normal": "Low gases within normal limits",
                "PD": "Partial discharge, very high H2, tiny C2H2",
                "LED": "Low energy discharge, moderate C2H2",
                "HED": "High energy discharge, high acetylene C2H2",
                "T1": "Low temperature thermal fault below 300C",
                "T2": "Medium temperature thermal 300-700C",
                "T3": "High temperature thermal above 700C, high C2H4",
            },
            "instructions": "IEC 60599 transformer fault category from dissolved gas analysis?",
        },
        "is_h2_dominant": {
            "type": "noul",
            "criteria": {"description": "Hydrogen dominates hydrocarbons"},
            "instructions": "Is H2 strongly elevated over hydrocarbon gases?",
        },
        "is_c2h2_arcing": {
            "type": "noul",
            "criteria": {"description": "Acetylene arcing signature"},
            "instructions": "Is acetylene C2H2 significantly elevated indicating arcing or discharge?",
        },
        "is_c2h4_high_thermal": {
            "type": "noul",
            "criteria": {"description": "Ethylene high-temperature thermal"},
            "instructions": "Does ethylene C2H4 dominate total hydrocarbons indicating medium-high temperature overheating?",
        },
        "severity": {
            "type": "score",
            "criteria": ["Normal", "Caution", "Warning", "Critical"],
            "instructions": "Rate the operational severity of this DGA profile.",
        },
    }


QUESTION_BUILDERS = {"D1": questions_d1, "D2": questions_d2, "D3": questions_d3, "D0": questions_d0}


def parse_systemone_answers(answers: dict, main_q: str, classes: list):
    """解析 /v1/systemone 返回 → (P_S1 全类别概率, confidence, 概念向量 dict)。

    返回的 probs 按 classes 顺序对齐；choice 缺失类别补 0 后归一化。
    概念向量：noul → [0,1] 概率；score → 归一化期望分值 score/(L-1)。
    """
    probs, confidence, concepts = None, None, {}
    for q, a in answers.items():
        t = a.get("type")
        if q == main_q and t == "choice":
            raw = a.get("probabilities", {}) or {}
            p = np_zeros(len(classes))
            for i, c in enumerate(classes):
                p[i] = float(raw.get(c, 0.0))
            s = p.sum()
            probs = p / s if s > 0 else np_full(len(classes), 1.0 / len(classes))
            confidence = float(a.get("confidence", np.nan))
        elif t == "noul":
            concepts[q] = float(a.get("noul", np.nan))
        elif t == "score":
            crit = a.get("probabilities", {})
            n_lv = len(crit) if crit else 4
            sc = float(a.get("score", np.nan))
            concepts[q] = sc / max(n_lv - 1, 1) if sc == sc else np.nan
    return probs, confidence, concepts


def np_zeros(n):
    import numpy as np
    return np.zeros(n)


def np_full(n, v):
    import numpy as np
    return np.full(n, v)


# ------------------------------------------------------------------ Ollama 客户端
class OllamaClient:
    def __init__(self, base: str = cfg.OLLAMA_BASE, timeout: float = cfg.HTTP_TIMEOUT_S1):
        self.base = base.rstrip("/")
        self._client = httpx.Client(trust_env=False, timeout=timeout)

    def close(self):
        self._client.close()

    def systemone(self, model: str, state: str, questions: dict) -> dict:
        payload = {"model": model, "state": state, "questions": questions}
        r = self._client.post(f"{self.base}/v1/systemone", json=payload)
        r.raise_for_status()
        return r.json()

    def chat(self, model: str, messages: list, think: bool = False,
             num_predict: int = 12, temperature: float = 0.0) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "think": think,
            "stream": False,
            "options": {"num_predict": num_predict, "temperature": temperature},
        }
        r = self._client.post(f"{self.base}/api/chat", json=payload, timeout=cfg.HTTP_TIMEOUT_GEN)
        r.raise_for_status()
        return r.json()


def run_s1_on_frame(client: OllamaClient, ckpt: JsonlCheckpoint, ds: str,
                    split_name: str, frame, classes: list, model: str) -> dict:
    """对一帧样本逐条调用 System-1（跳过已完成），返回统计。通用循环供各阶段复用。"""
    q = QUESTION_BUILDERS[ds]()
    main_q = list(q.keys())[0]
    t0 = time.perf_counter()
    done = skip = 0
    guard = OutageGuard()
    for _, row in frame.iterrows():
        r = systemone_with_checkpoint(
            client, ckpt, dataset=ds, split=split_name,
            sample_id=row["sample_id"], state=row["state_text"],
            model=model, questions=q, main_q=main_q, classes=classes)
        guard.update(r)
        done += r is not None
        skip += r is None
    return {"new_calls": done, "skipped_cached": skip,
            "wall_s": round(time.perf_counter() - t0, 1)}


def systemone_with_checkpoint(client: OllamaClient, ckpt: JsonlCheckpoint, *,
                              dataset: str, split: str, sample_id: str, state: str,
                              model: str, questions: dict, main_q: str, classes: list,
                              retry: int = cfg.MAX_RETRY) -> dict:
    """带断点续传与重试的 System-1 单样本调用。已完成的样本直接返回 None。"""
    if ckpt.has(model, sample_id):
        return None
    payload_hash = hashlib.sha256(
        json.dumps({"model": model, "state": state, "questions": questions},
                   sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:12]
    rec = {
        "dataset": dataset, "split": split, "sample_id": sample_id,
        "model": model, "endpoint": "/v1/systemone", "raw_hash": payload_hash,
    }
    t0 = time.perf_counter()
    err = None
    for attempt in range(retry):
        try:
            resp = client.systemone(model, state, questions)
            lat = (time.perf_counter() - t0) * 1000
            probs, conf, concepts = parse_systemone_answers(resp.get("answers", {}), main_q, classes)
            rec.update({
                "latency_ms": round(lat, 1), "rss_mb": round(_rss_mb(), 1),
                "input_tokens": resp.get("usage", {}).get("input_tokens"),
                "output_tokens": resp.get("usage", {}).get("output_tokens"),
                "parse_ok": probs is not None,
                "probs": {c: round(float(p), 6) for c, p in zip(classes, probs)} if probs is not None else None,
                "confidence": conf, "concepts": concepts,
                "raw": resp.get("answers", {}),
            })
            ckpt.append(rec)
            return rec
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            time.sleep(cfg.RETRY_BACKOFF_S * (attempt + 1))
    rec.update({
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "rss_mb": round(_rss_mb(), 1), "parse_ok": False, "error": err,
        "probs": None, "confidence": None, "concepts": {},
    })
    ckpt.append(rec)
    return rec


# ------------------------------------------------------------------ 生成式 SLM 对照（qwen3.5:4b）
GEN_LABEL_PROMPT = (
    "You are a power-system fault classifier. Read the case and answer with EXACTLY ONE label "
    "from this list: {labels}. No explanation, no punctuation, just the label.\n\nCase: {state}\nLabel:"
)

# 公平信息对照（修复漏洞 1/2/3）：生成式对照与 System-1 主 choice 问题获得
# 完全相同的任务指令与类别定义；CoT 模式放开原生思考链并给足算力预算。
FAIR_GEN_PROMPT = (
    "You are a senior power-system decision analyst.\n"
    "Task: {instructions}\n\n"
    "Label definitions:\n{criteria_lines}\n\n"
    "Case: {state}\n"
    "{answer_req}"
)
_ANSWER_REQ_DIRECT = (
    "Answer with EXACTLY ONE label from: {labels}. "
    "No explanation, no punctuation, just the label.\nLabel:"
)
_ANSWER_REQ_COT = (
    "Think step by step briefly. Keep reasoning under 120 words. "
    "Then on the LAST line output exactly: ANSWER: <one of {labels}>"
)
# 止损备选：不触发 think=True 隐藏思考死循环的显式短链推理（解析率 ~100%，~20-30 s/条）
_ANSWER_REQ_COTX = (
    "Briefly reason in 1-2 short sentences, then on the LAST line output exactly: "
    "ANSWER: <one of {labels}>"
)


def build_fair_gen_prompt(ds: str, state: str, cot: bool = False, cotx: bool = False) -> str:
    """用与 System-1 主 choice 问题完全相同的 instructions 与 criteria 定义
    构造生成式对照 prompt（消除信息不对等的稻草人漏洞）。
    cot=True：think=True 思考链；cotx=True：think=False 显式短链（止损备选）。"""
    q = QUESTION_BUILDERS[ds]()
    main = q[list(q.keys())[0]]
    labels = list(main["options"])
    crit = "\n".join(f"- {k}: {v}" for k, v in main["criteria"].items())
    req_t = _ANSWER_REQ_COTX if cotx else (_ANSWER_REQ_COT if cot else _ANSWER_REQ_DIRECT)
    req = req_t.format(labels=", ".join(labels))
    return FAIR_GEN_PROMPT.format(instructions=main["instructions"],
                                  criteria_lines=crit, state=state, answer_req=req), labels


def generate_with_checkpoint(client: OllamaClient, ckpt: JsonlCheckpoint, *,
                             dataset: str, split: str, sample_id: str, state: str,
                             model: str, classes: list, mode: str = "zsf",
                             few_shot_examples: list = None,
                             num_predict: int = None, retry: int = cfg.MAX_RETRY) -> dict:
    """生成式对照。
    mode='zsf' 公平零样本 / 'fsf' 公平少样本（训练折分层示例，零泄露）：
      与 System-1 主 choice 问题完全相同的 instructions + 类别定义；
    mode='cot' 公平思考链：放开 think=True，num_predict=320（算力预算与 4B System-1 可比）；
    mode='zs'/'fs'（遗留）：旧版极简 prompt，仅保留兼容，不再用于正式对照。"""
    if ckpt.has(f"{model}:{mode}", sample_id):
        return None
    cot = mode.startswith("cot") and mode != "cotx"  # think=True 思考链
    cotx = mode == "cotx"                            # think=False 显式短链（止损备选）
    fair = mode in ("zsf", "fsf") or cot or cotx
    if num_predict is None:
        # CoT 默认 1024：thinking+content 合并计 token，320/768 已实证 100% 截断（B3 归档）；
        # cotx 显式短链给 180（2-3 句推理 + ANSWER 行，~25-35 s/条）
        num_predict = 1024 if cot else (180 if cotx else 12)
    labels = ", ".join(classes)
    if fair:
        prompt, fair_labels = build_fair_gen_prompt(dataset, state, cot=cot, cotx=cotx)
        labels = ", ".join(fair_labels)
    else:
        prompt = GEN_LABEL_PROMPT.format(labels=labels, state=state)
    messages = []
    if mode == "fsf" and few_shot_examples:
        for ex_state, ex_label in few_shot_examples:
            ex_prompt, _ = build_fair_gen_prompt(dataset, ex_state, cot=False)
            messages.append({"role": "user", "content": ex_prompt})
            messages.append({"role": "assistant", "content": ex_label})
    elif mode == "fs" and few_shot_examples:
        for ex_state, ex_label in few_shot_examples:
            messages.append({"role": "user", "content": GEN_LABEL_PROMPT.format(labels=labels, state=ex_state)})
            messages.append({"role": "assistant", "content": ex_label})
    messages.append({"role": "user", "content": prompt})
    rec = {
        "dataset": dataset, "split": split, "sample_id": sample_id,
        "model": f"{model}:{mode}", "endpoint": "/api/chat",
    }
    t0 = time.perf_counter()
    err = None
    for attempt in range(retry):
        try:
            resp = client.chat(model, messages, think=cot, num_predict=num_predict)
            lat = (time.perf_counter() - t0) * 1000
            msg = resp.get("message", {}) or {}
            text = msg.get("content", "")
            thinking = msg.get("thinking", "")
            usage = {"input_tokens": resp.get("prompt_eval_count"),
                     "output_tokens": resp.get("eval_count")}
            pred = parse_cot_answer(text, classes) if (cot or cotx) else parse_label_from_text(text, classes)
            rec.update({
                "latency_ms": round(lat, 1), "rss_mb": round(_rss_mb(), 1),
                **usage, "raw_text": text,
                "thinking_chars": len(thinking or ""),
                "thinking_tail": (thinking or "")[-400:] if thinking else "",
                "pred_label": pred,
                "parse_ok": pred is not None,
            })
            ckpt.append(rec)
            return rec
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            time.sleep(cfg.RETRY_BACKOFF_S * (attempt + 1))
    rec.update({"latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "rss_mb": round(_rss_mb(), 1), "parse_ok": False, "error": err,
                "raw_text": None, "pred_label": None})
    ckpt.append(rec)
    return rec


def parse_cot_answer(text: str, classes: list):
    """CoT 输出解析：优先取最后一行 'ANSWER: <label>'（容忍 Markdown 包装），
    兜底全文本整词边界扫描（取最后一次出现，避免推理开头提及反例被误判）。"""
    if not text:
        return None
    import re
    m = list(re.finditer(r"ANSWER\s*[:：]\s*([*`'\"\s]*)([A-Za-z0-9_<>+\-]+)", text))
    if m:
        cand = m[-1].group(2).strip().strip("*`'\"").strip()
        for c in classes:
            if cand == c or cand.lower() == c.lower():
                return c
    return parse_label_from_text(text, classes, prefer_last=True)


def parse_label_from_text(text: str, classes: list, prefer_last: bool = False):
    """从生成文本中解析类别标签：
    1) 精确匹配（去除首尾空白与常见标点/Markdown 符号，大小写不敏感）；
    2) 大小写敏感的整词边界匹配（防止 'stable' 误命中 'unstable'，'LED'/'HED' 误命中 'failed'/'reached'/'led to'）；
    3) 大小写不敏感的整词边界匹配（跳过 <=3 字母全大写纯字母缩写，避免英文动词 'led' 误触发 'LED'）。
    prefer_last=True 时取文本末尾最后命中者（适合 CoT 兜底），否则取最早命中者。"""
    if not text:
        return None
    import re
    t = text.strip()
    t_clean = t.strip("*`'\".,:;!?()[] \t\r\n")
    for c in classes:
        if t == c or t_clean == c or t_clean.lower() == c.lower():
            return c

    def _scan(case_sensitive: bool):
        flags = 0 if case_sensitive else re.IGNORECASE
        hits = []
        for c in classes:
            # 短纯字母全大写缩写（如 LED/HED/PD）不做大小写不敏感自由文本匹配，防止英文常见词 'led' 误触发
            if not case_sensitive and len(c) <= 3 and c.isalpha() and c.isupper():
                continue
            pat = r"(?<![A-Za-z0-9_])" + re.escape(c) + r"(?![A-Za-z0-9_])"
            for m in re.finditer(pat, t, flags=flags):
                hits.append((m.start(), m.end(), len(c), c))
        if not hits:
            return None
        if prefer_last:
            hits.sort(key=lambda x: (x[1], x[2]))
            return hits[-1][3]
        hits.sort(key=lambda x: (x[0], -x[2]))
        return hits[0][3]

    return _scan(case_sensitive=True) or _scan(case_sensitive=False)
