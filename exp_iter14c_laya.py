# -*- coding: utf-8 -*-
"""Stage B1.3（路线 B）：开源 System-1 模型 Laya 对照（exp_iter14c）。规格见 实验协议 Stage B1.3。

动机：Tev1 是闭源模型；补一个可下载权重的开源 System-1（直接输出选择概率、不走自回归生成）作参照，
说明“原生概率头 + 外部校准 + Bayes 决策”并非某一闭源模型的特例。

止损门（任一不过即记录到 iter14c_laya_gate.json 后以退出码 3 跳过，不重试、不拖累后续阶段）：
  ① 安装失败（pip install laya 之后仍无法 import；安装前后记录 torch / transformers 等版本变动）；
  ② 权重下载失败（优先 convaiinnovations/laya-multilingual，失败再试 convaiinnovations/laya）；
  ③ 接口不兼容（Agent 构造 / predict 的调用方式与预期不符）；
  ④ 退化（10 条冒烟中有效不足 8 条，或答案几乎全同类 / 概率全为 1.0）。
通过后跑 301 条测试集 + 213 条训练池早批，直接写同构的 s1_laya.jsonl（variant = laya，只含主问概率，不含概念问）。
输入文本与所有方法相同（叙述前 300 词）；问题 = 与 Tev1 主问相同的任务说明与 8 类判据。
零云端 API 费用（权重经 HF 镜像下载）。s1_laya.jsonl 只追加、不覆盖。

用法：
  python exp_iter14c_laya.py [--splits test,pool_early] [--threads 6] [--skip-smoke]
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exp_iter11_phmsa_pilot as m  # noqa: E402
import exp_iter11b_qwen as q11b  # noqa: E402

OUT, K = m.OUT, m.K
VARIANT = "laya"
REPOS = ("convaiinnovations/laya-multilingual", "convaiinnovations/laya")
CK_PATH = os.path.join(OUT, f"s1_{VARIANT}.jsonl")
GATE = os.path.join(OUT, f"iter14c_{VARIANT}_gate.json")


def log(msg):
    print(f"[iter14c|{VARIANT}] {msg}", flush=True)


def save_gate(stage, ok, detail):
    try:
        g = json.load(open(GATE, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        g = {}
    g.update({"stage_failed": None if ok else stage, "pass": ok, "detail": detail, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    json.dump(g, open(GATE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def stop(stage, detail):
    log(f"止损门未通过（{stage}）：{detail}")
    save_gate(stage, False, detail)
    print(f"ITER14C_SKIPPED {stage}", flush=True)
    return 3


def questions():
    """问题优先以 dict 传入（官方口径）；接口只接受列表时由 predict 再包成 list。"""
    q = m.questions()["cause_category"]
    return {"cause_category": {"type": "choice", "instructions": q["instructions"], "criteria": q["criteria"]}}


def import_laya():
    """安装时带上依赖（避免缺小依赖误触止损门）；安装前后记录 torch / transformers 版本，若有变动写进日志。"""
    try:
        return importlib.import_module("laya"), None, {}
    except ImportError as e:
        missing = getattr(e, "name", None)
    last, changes = None, {}
    for extra in ([], ["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]):      # 默认源不通时换国内镜像再试一次
        try:
            before = _versions()
            subprocess.run([sys.executable, "-m", "pip", "install", "laya", "--quiet", "--timeout", "60", "--upgrade-strategy", "only-if-needed",
                            *extra], check=True, timeout=1500)
            laya = importlib.import_module("laya")
            after = _versions()
            changes = {k: (before.get(k), after.get(k)) for k in after if before.get(k) != after.get(k)}
            print(f"[iter14c|{VARIANT}] 已安装 laya（{'默认源' if not extra else '清华镜像'}）；缺失依赖 {missing}；版本变动 {changes}", flush=True)
            return laya, None, changes
        except Exception as e:  # noqa: BLE001
            last = f"{e!r}"[:300]
    return None, f"pip install laya 失败（默认源与清华镜像均不通；缺失依赖 {missing}）：{last}", changes


def _versions():
    import importlib.metadata as md
    out = {}
    for pkg in ("torch", "transformers", "numpy", "huggingface-hub"):
        try:
            out[pkg] = md.version(pkg)
        except Exception:  # noqa: BLE001
            out[pkg] = None
    return out


def make_agent(laya, repo, threads):
    """优先官方入口 laya.load(repo)，再退回 Agent / Laya 构造；逐个候选签名尝试。"""
    cls, last = getattr(laya, "Agent", None) or getattr(laya, "Laya", None), None
    cands = []
    if callable(getattr(laya, "load", None)):
        cands += [("laya.load", {"device": "cpu"}), ("laya.load", {})]
    if cls is not None:
        cands += [("Agent", {"device": "cpu", "max_len": 8192}), ("Agent", {"device": "cpu"}), ("Agent", {"max_len": 8192}), ("Agent", {})]
    for how, kw in cands:
        try:
            ag = laya.load(repo, **kw) if how == "laya.load" else cls(repo, **kw)
            for name in ("max_len", "max_length"):       # 叙述可达 300 词，避免被默认的 512 token 上限截断
                if hasattr(ag, name) and not kw.get("max_len"):
                    try:
                        setattr(ag, name, 8192)
                    except Exception:  # noqa: BLE001
                        pass
            if hasattr(ag, "device") and kw.get("device") and ag.device != kw["device"]:
                ag.device = "cpu"
            return ag, f"{how}{json.dumps(kw)}"
        except TypeError as e:
            last = repr(e)[:200]
    raise RuntimeError(f"Agent 构造签名不兼容：{last}")


def parse(ans):
    """答案 → 8 类概率（按 m.CLASSES 顺序）。"""
    if not isinstance(ans, dict):
        return None
    for key in ("probabilities", "probs", "probability"):
        d = ans.get(key)
        if isinstance(d, dict) and d:
            p = np.array([float(d.get(c, d.get(str(c), 0.0)) or 0.0) for c in m.CLASSES])
            return p / p.sum() if p.sum() > 0 else None
        if isinstance(d, (list, tuple)) and len(d) == K:
            p = np.array([float(x) for x in d])
            return p / p.sum() if p.sum() > 0 else None
    ch = ans.get("choice") or ans.get("answer") or ans.get("label")
    if ch in m.CLASSES:
        p = np.zeros(K)
        p[m.CLASSES.index(ch)] = 1.0
        return p
    return None


def _answer(out):
    """模型返回值 → cause_category 的答案字典（找不到返回 None）。"""
    if not isinstance(out, dict):
        return None
    if not isinstance(out.get("answers"), dict) and parse(out) is not None:
        return out
    ans = out.get("answers", {})
    v = ans.get("cause_category") if isinstance(ans, dict) else None
    return v if isinstance(v, dict) else None


def _call_forms(state, qs):
    """predict 的三种候选调用方式：(state, questions) → (state, [questions]) → 批式 ([{"state", "questions"}],)。"""
    forms = [(state, qs)]
    if isinstance(qs, dict):
        forms.append((state, [qs]))
    return forms + [([{"state": state, "questions": [qs] if isinstance(qs, dict) else qs}],)]


def predict(ag, state, qs):
    """按候选方式依次调用，签名不匹配（TypeError）或返回空 / 不可解析时换下一种。→ (模型返回值, 错误串)。"""
    err, last = None, None
    for args in _call_forms(state, qs):
        try:
            out = ag.predict(*args)
        except TypeError as e:
            err = err or repr(e)[:200]
            continue
        if isinstance(out, list):
            out = out[0] if out and isinstance(out[0], dict) else {}
        if parse(_answer(out)) is not None:
            return out, None
        err, last = err or "unparsed_answer", out if out is not None else last
    return last, err


def record(ag, qs, row):
    rec = {"sample_id": row.sample_id, "variant": VARIANT, "split": row.split}
    t = time.time()
    try:
        out, err = predict(ag, row.state, qs)
        ans = _answer(out) if out is not None else None
        p = parse(ans) if ans is not None else None
        rec["latency_s"] = round(time.time() - t, 2)
        if p is None:
            rec.update(error=err or "unparsed_answer", raw=str(ans)[:200])
        else:
            rec["answers"] = {"cause_category": {"type": "choice", "choice": m.CLASSES[int(p.argmax())],
                                                 "probabilities": {c: float(v) for c, v in zip(m.CLASSES, p)}}}
    except Exception as e:  # noqa: BLE001
        rec.update(error=repr(e)[:200], latency_s=round(time.time() - t, 2))
    return rec


def valid_ids():
    ok = set()
    if os.path.exists(CK_PATH):
        for r in m._read_jsonl(CK_PATH):
            if not r.get("error"):
                ok.add(r["sample_id"])
    return ok


def main(splits, threads, skip_smoke):
    laya, err, changes = import_laya()
    if laya is None:
        return stop("install", err)
    try:
        import torch
        torch.set_num_threads(threads)
    except Exception:  # noqa: BLE001
        pass
    ag, used, model_name = None, None, None
    errs = []
    for repo in REPOS:
        try:
            ag, used = make_agent(laya, repo, threads)
            model_name = getattr(ag, "model_name", None) or getattr(ag, "model", None) or repo
            break
        except Exception as e:  # noqa: BLE001
            errs.append(f"{repo}: {e!r}"[:300])
    if ag is None:
        return stop("download", errs)
    log(f"已加载 {model_name}（构造方式 {used}）；安装导致的版本变动 {changes}")
    qs, frame = questions(), pd.read_csv(os.path.join(OUT, "pilot_frame.csv"), dtype={"sample_id": str})
    try:
        if not skip_smoke:
            sel = frame[frame.split == "test"].sample(10, random_state=m.cfg.GLOBAL_SEED)
            recs = [record(ag, qs, row) for _, row in sel.iterrows()]
            ok = [r for r in recs if not r.get("error")]
            choices = [r["answers"]["cause_category"]["choice"] for r in ok]
            conf = [max(r["answers"]["cause_category"]["probabilities"].values()) for r in ok]
            reasons = []
            if len(ok) < 8:
                reasons.append(f"有效 {len(ok)}/10（{[r.get('error') for r in recs if r.get('error')][:2]}）")
            if len(set(choices)) < 3:
                reasons.append(f"10 条冒烟只出现 {len(set(choices))} 个不同类别")
            if conf and float(np.mean(conf)) > 0.999:
                reasons.append(f"概率几乎全为 1.0（均值 {np.mean(conf):.4f}），疑似硬标签或退化")
            if reasons:
                return stop("smoke", reasons)
            log(f"冒烟通过：有效 {len(ok)}/10，不同类别 {len(set(choices))}，平均最大概率 {np.mean(conf):.3f}，"
                f"延迟中位 {np.median([r['latency_s'] for r in ok]):.1f}s")
        save_gate("smoke", True, {"model": str(model_name), "ctor": used, "version_changes": changes})
        for split in splits:
            if split == "test":
                sel = frame[frame.split == "test"]
            else:
                pool = frame[frame.split == "pool"]
                sel = pool[pool.sample_id.isin(q11b.early_pool_ids(pool))].sort_values("sample_id")
            todo = sel[~sel.sample_id.isin(valid_ids())]
            log(f"split={split} total={len(sel)} todo={len(todo)}")
            t0 = time.time()
            with open(CK_PATH, "a", encoding="utf-8") as f:
                for k, (_, row) in enumerate(todo.iterrows()):
                    rec = record(ag, qs, row)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    if (k + 1) % 20 == 0 or k + 1 == len(todo):
                        log(f"{split} {k + 1}/{len(todo)} last={rec.get('latency_s')}s "
                            f"ETA={(time.time() - t0) / (k + 1) * (len(todo) - k - 1) / 60:.0f}m err={rec.get('error')}")
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()[-600:]
        return stop("interface", tb)
    print("ITER14C_DONE", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="test,pool_early")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--skip-smoke", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    print("EXIT=0" if main([x.strip() for x in a.splits.split(",") if x.strip()], a.threads, a.skip_smoke) == 0 else "EXIT=3")
