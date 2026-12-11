# -*- coding: utf-8 -*-
"""Stage B3（路线 B）：第二套独立自由文本数据集 D6 —— 下载、清洗、体检。规格见 实验协议 Stage B3。

首选：OSHA Severe Injury Reports（跨机构公开库）的能源行业子集（NAICS 2211 电力 / 2212 燃气 / 211 油气开采 / 213 油气服务）。
       叙述 = Final Narrative（事件叙述自由文本）；标签取自结构化的分类字段，在运行时判定用哪一列：
         * 有 NatureTitle（伤害性质）→ 用它 + 伤害性质规则（7 类：截肢 / 烧灼伤 / 可致命全身性 / 头眼 / 骨折 / 软组织 / 其他）；
         * 只有 EventTitle 时，按其取值更像“伤害性质”还是“事件机制”自动选择：
           像事件机制（OIICS 口径）→ 用事件机制规则（7 类：电接触与有害暴露 / 火灾爆炸 / 打击夹压 / 坠落滑绊 / 交通运输 / 过度用力 / 其他）。
       实际采用哪种、每条原始取值归到哪一类，全部写进 d6_meta.json / d6_label_map.csv / 体检报告，供项目组核对。
备选：OSHA 下载失败 / 关键列缺失 / 合格样本不足时，降级为 PHMSA 危险液体管道事故库（HL：与 D5 同机构、不同库，标签与代价矩阵沿用 D5）。
任务口径（待审）：事故叙述文本的自动分诊（Automated Triage），不是事发前预测。

本脚本只到体检报告为止：不跑任何 LLM / 4B 推理，报告交项目组审批后才允许启动 D6 的 4B 推理。
防泄露：按事件日期的年份做严格 Out-of-Time 切分（训练池 = 较早年份，测试 = 较晚年份）；完全相同的叙述只保留一条；
       TF-IDF+LR 冒烟基线的超参只在训练子集内 3 折选；与 D5 相同的嵌套子集抽样（p11._sub）、3 个种子、300 词截断。测试集只用于最终汇报。

产出（runs/dataset_d6/）：d6_frame.csv（sample_id, split, date, year, y, nw_full, stem_hit, state）、d6_label_map.csv（原始标签取值 → 类别）、
       d6_smoke_tfidf.csv、d6_meta.json、d6_audit_report.md。原始下载存 data/raw/osha/（备选存 data/raw/phmsa_hl/）。

用法：
  python exp_iter15_d6_build.py                      # 下载 + 体检 + 报告
  python exp_iter15_d6_build.py --fixture X.csv --out D   # 不下载，用本地 CSV 走完整流程（离线自测 / 复算）
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
import zipfile  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import config as cfg  # noqa: E402
import exp_iter11_phmsa_pilot as m  # noqa: E402  只复用 _state / _sub / _splits / 超参网格，不触发任何推理

URL_OSHA_PAGE = "https://www.osha.gov/severe-injury-reports"      # “Download the full SIR data set”按钮的实际地址由页面脚本写入
URL_OSHA = "https://www.osha.gov/sites/default/files/January2015toDecember2025.zip"   # 旧的 severeinjury.csv 已 404
URL_HL = ("https://www.phmsa.dot.gov/sites/phmsa.dot.gov/files/data_statistics/pipeline/"
          "accident_hazardous_liquid_jan2010_present.zip")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
PROXY_CANDIDATES = tuple(p for p in dict.fromkeys((cfg.PROXY_URL, os.environ.get("JEV_PROXY_URL", ""))) if p)   # 环境变量可覆盖 / 追加本机代理端口
NAICS_PREFIX = ("2211", "2212", "211", "213")
MIN_WORDS, MAX_WORDS = 15, 300
N_TEST, N_POOL, MIN_CLASS_TOTAL, MAX_DL_MB, MIN_ROWS = 200, 150, 10, 800, 700
SEEDS, SMOKE_SIZES, K_MISS = tuple(m.SEEDS), (25, 50, 100), 5.0

# ---- 标签来源 A：NatureTitle（伤害性质）---------------------------------------------------------------------------------------------
NATURE = dict(
    classes=["AMPUTATION", "BURN", "SYSTEMIC_LIFE_THREAT", "HEAD_EYE", "FRACTURE", "SOFT_TISSUE", "OTHER"],
    short=["AMP", "BURN", "SYS", "HEAD", "FRAC", "SOFT", "OTH"], threat={0, 2, 3},
    rules=[  # (类别, 定义, 词干)。各类按命中的词干个数取最大（并列取靠前者）；同一组词干也用于“关键词直出率”与零训练规则基线
        (0, "截肢 / 眼球摘除", [r"amputat", r"enucleat"]),
        (1, "烧灼伤（含烟雾吸入、电灼伤、化学灼伤）", [r"\bburn", r"smoke inhal", r"\bfire"]),
        (2, "全身性 / 可致命（电击、窒息、中毒、中暑、低体温、溺水、心脑事件）",
         [r"electric", r"electrocut", r"asphyx", r"poison", r"heat", r"hypotherm", r"frostbite", r"drown", r"cardiac", r"stroke"]),
        (3, "头 / 眼（脑震荡、颅骨、意识丧失、视力）", [r"concuss", r"brain", r"head", r"skull", r"conscious", r"\beye", r"vision", r"optic"]),
        (4, "骨折", [r"fractur", r"broken", r"compress"]),
        (5, "软组织 / 机械伤（挤压、刺伤、裂伤、脱位、扭伤、神经肌腱等）",
         [r"crush", r"punctur", r"lacerat", r"\bcut", r"avulsion", r"deglov", r"nerve", r"torn", r"dislocat", r"sprain", r"strain", r"hernia",
          r"ligament", r"tendon", r"muscle", r"internal", r"pneumothorax", r"ingest", r"hearing", r"\bfall", r"stab", r"\bbite"]),
    ],
    rationale=[
        "把高危类漏判为非高危类 = 5：截肢、可致命的全身性事件、头 / 眼损伤多数不可逆，漏分诊会错过必须优先开展的现场调查与工程整改",
        "把非高危类误判为高危类 = 1：多一次不必要的优先复核",
        "高危类内部互判 = 0.5：仍会触发优先响应，只是处置与调查重点不同",
        "其余误判 = 1；与 D5 相同的矩阵结构（漏判 = 5、高危内互判 = 0.5、其余 = 1，汇报时除以最大值归一化）",
    ])
# ---- 标签来源 B：EventTitle（OIICS 事件机制）------------------------------------------------------------------------------------------
EVENT = dict(
    classes=["ELECTRIC_EXPOSURE", "FIRE_EXPLOSION", "STRUCK_CAUGHT", "FALL_SLIP_TRIP", "TRANSPORT", "OVEREXERTION", "OTHER"],
    short=["ELEC", "FIRE", "CAUGHT", "FALL", "TRANS", "OVER", "OTH"], threat={0, 1, 2},
    rules=[
        (0, "电接触 / 暴露于有害物质或环境（OIICS 第 5 组 + 触电）",
         [r"electric", r"shock", r"exposure", r"harmful", r"temperature", r"oxygen", r"caustic", r"chemical", r"drown"]),
        (1, "火灾 / 爆炸（OIICS 第 3 组）", [r"fire", r"explos", r"flame", r"ignit", r"blast"]),
        (2, "物体打击 / 夹压 / 设备接触（OIICS 第 0 组）", [r"struck", r"caught", r"compress", r"crush", r"rubbed", r"abras", r"contact", r"pinch"]),
        (3, "坠落 / 滑倒 / 绊倒（OIICS 第 1 组）", [r"fall", r"slip", r"trip", r"jump"]),
        (4, "交通运输事件（OIICS 第 2 组）", [r"transport", r"vehicle", r"road", r"highway", r"pedestrian", r"aircraft", r"boat", r"rail"]),
        (5, "过度用力 / 身体反应（OIICS 第 6 组）", [r"overexert", r"bodily reaction", r"repetitive", r"lift"]),
    ],
    rationale=[
        "把高危类漏判为非高危类 = 5：电接触与有害暴露、火灾爆炸、夹压打击是电力 / 油气作业里可致命或致残的事件机制，漏分诊会错过必须优先开展的现场调查",
        "把非高危类误判为高危类 = 1：多一次不必要的优先复核",
        "高危类内部互判 = 0.5：仍会触发优先响应，只是处置与调查重点不同",
        "其余误判 = 1；与 D5 相同的矩阵结构（漏判 = 5、高危内互判 = 0.5、其余 = 1，汇报时除以最大值归一化）",
    ])
# ---- 标签来源 C：Event 数字代码前缀（仅 2015–2023；2024 年起 OSHA 更换了编码词表，不跨断层）----------------------------------
# 类别与代码前缀为项目组 2026-12-09 指定；labels 来自结构化代码，词干只用于“关键词直出率”与零训练规则基线（须经审核）。
EVENT_CODE = dict(
    classes=["ELECTRIC_EXPOSURE", "FIRE_EXPLOSION", "THERMAL_CHEM_EXPOSURE", "CAUGHT_COMPRESSED", "STRUCK_BY", "FALL_SLIP_TRIP",
             "TRANSPORT", "OTHER"],
    short=["ELEC", "FIRE", "THERM", "CAUGHT", "STRUCK", "FALL", "TRANS", "OTH"], threat={0, 1, 2},
    prefixes=[("51",), ("3",), ("52", "53", "54", "55", "56", "57", "58", "59"), ("64",), ("62",), ("4",), ("2",)],
    rules=[
        (0, "触电 / 电弧（Event 51*）", [r"electric", r"electrocut", r"\bshock", r"\barc\b", r"voltage", r"\blive\b"]),
        (1, "火灾 / 爆炸（Event 3*）", [r"\bfire", r"explos", r"\bflame", r"ignit", r"\bblast", r"flash"]),
        (2, "热 / 冷 / 化学及有害物质暴露（Event 52*–59*）",
         [r"\bheat\b", r"exhaust", r"dehydrat", r"hypotherm", r"frostbite", r"\bcold\b", r"chemical", r"caustic", r"\bfume", r"\bvapor",
          r"inhal", r"\bgas", r"oxygen", r"poison", r"toxic", r"\bskin", r"\beye", r"ingest"]),
        (3, "被夹 / 挤压（Event 64*）", [r"\bcaught", r"pinch", r"compress", r"crush", r"wedge", r"entangl", r"amputat", r"deglov"]),
        (4, "被物体打击（Event 62*）", [r"\bstruck", r"\bhit\b", r"falling object", r"flew", r"\bfell on"]),
        (5, "坠落 / 滑倒 / 绊倒（Event 4*）", [r"\bfall", r"\bfell\b", r"\bslip", r"\btrip", r"ladder", r"\bjump"]),
        (6, "交通运输事件（Event 2*）", [r"vehicle", r"\btruck", r"crash", r"collid", r"\bdriv", r"highway", r"forklift", r"traffic", r"backed"]),
    ],
    rationale=[
        "把高危类漏判为非高危类 = 5：触电、火灾爆炸、热 / 化学暴露在电力与油气作业中可直接致命，漏分诊会错过必须优先开展的现场调查",
        "把非高危类误判为高危类 = 1：多一次不必要的优先复核",
        "高危类内部互判 = 0.5：仍会触发优先响应，只是处置与调查重点不同",
        "其余误判 = 1；与 D5 相同的矩阵结构（漏判 = 5、高危内互判 = 0.5、其余 = 1，汇报时除以最大值归一）",
    ])
YEAR_MAX_EVENT, T_EVENT = 2023, 2022            # 只用 2015–2023；训练池 = 2015–2021，测试 = 2022–2023
GATE_MIN_CLASSES, GATE_MIN_PER_CLASS, GATE_MIN_ELIGIBLE, GATE_MIN_TEST = 6, 5, 600, 180
RATIONALE_HL = [  # 备选库：与 D5（PHMSA 燃气）完全相同
    "漏判管道完整性威胁类（开挖/腐蚀/管材焊缝）为非威胁类 = 5：会错过必须的开挖复核与完整性检测",
    "把非威胁类误判为威胁类 = 1：多一次不必要的检测",
    "威胁类内部互判 = 0.5：仍会触发检测，只是处置方式不同", "其余误判 = 1（与 D5 相同）",
]


def log(msg):
    print(f"[iter15] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ------------------------------------------------------------------ download
def download(url, dst):
    """先直连（忽略系统代理），失败再走 cfg.PROXY_URL；流式写盘，超过 MAX_DL_MB 视为异常。"""
    import requests
    if os.path.exists(dst) and os.path.getsize(dst) > 10_000:
        return {"route": "cached", "bytes": os.path.getsize(dst)}
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp, last = dst + ".part", None
    routes = [("direct", {"http": None, "https": None})] + [(f"proxy {p}", {"http": p, "https": p}) for p in PROXY_CANDIDATES]
    for tag, proxies in routes:
        try:
            s, n, t0 = requests.Session(), 0, time.time()
            s.trust_env = False
            with s.get(url, stream=True, timeout=(20, 180), proxies=proxies, headers={"User-Agent": UA, "Accept": "*/*",
                                                                                       "Accept-Language": "en-US,en;q=0.9"}) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        n += f.write(chunk)
                        if n > MAX_DL_MB << 20:
                            raise RuntimeError(f"文件超过 {MAX_DL_MB} MB，中止")
            os.replace(tmp, dst)
            return {"route": tag, "bytes": n, "seconds": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001
            last = repr(e)[:300]
            log(f"下载失败（{tag}）：{last}")
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return {"error": last}


# ------------------------------------------------------------------ sources → 统一的 (id, date, year, title, narrative) 表
def _norm(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def find_col(d, cands):
    nc = {_norm(c): c for c in d.columns}
    return next((nc[c] for c in cands if c in nc), None)


def _read_csv_any(path, **kw):
    last = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            d = pd.read_csv(path, dtype=str, low_memory=False, encoding=enc, **kw)
            d.columns = [str(c).strip() for c in d.columns]
            return d
        except UnicodeDecodeError as e:
            last = e
    raise RuntimeError(f"无法解码 {path}：{last!r}")


def _to_year(s):
    s = s.fillna("").astype(str).str.strip()
    dt = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
    if dt.isna().mean() > 0.5:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dt = pd.to_datetime(s, errors="coerce")
    return dt


def load_osha(path):
    d = _read_csv_any(path)
    c_id, c_date, c_naics, c_title, c_narr, c_nature, c_state, c_evcode = (
        find_col(d, ("id", "reportid", "eventid")), find_col(d, ("eventdate", "date")), find_col(d, ("primarynaics", "primarynaicscode", "naics")),
        find_col(d, ("eventtitle", "eventtype", "title")), find_col(d, ("finalnarrative", "narrative", "eventdescription", "description")),
        find_col(d, ("naturetitle", "natureofinjury", "injurytitle", "nature")), find_col(d, ("state",)), find_col(d, ("eventcode", "event")))
    info = {"raw_rows": int(len(d)), "columns": list(d.columns)}
    if not all((c_date, c_naics, c_title, c_narr)):
        return None, {**info, "error": "缺少关键列（日期 / NAICS / 标签字段 / 叙述）"}
    naics = d[c_naics].fillna("").str.strip().str.replace(r"\.0$", "", regex=True)
    keep = naics.str[:4].map(lambda s: any(s.startswith(p) for p in NAICS_PREFIX)).to_numpy()
    dt = _to_year(d[c_date])
    keep &= (dt.notna() & d[c_narr].fillna("").str.strip().ne("")).to_numpy()
    d = d[keep]
    sid = "OSHA-" + (d[c_id].fillna("") if c_id else pd.Series([str(i) for i in range(len(d))], index=d.index)).str.strip()
    out = pd.DataFrame({"sample_id": sid, "date": dt[keep].dt.strftime("%Y-%m-%d"), "year": dt[keep].dt.year.astype(int),
                        "title": d[c_title].fillna("").str.strip(), "narrative": d[c_narr].fillna("").str.strip(),
                        "nature": d[c_nature].fillna("").str.strip() if c_nature else "", "naics": naics[keep],
                        "region": d[c_state].fillna("").str.strip() if c_state else "",
                        "event_code": d[c_evcode].fillna("").str.strip().str.replace(r"\.0$", "", regex=True) if c_evcode else ""})
    out = out[out.sample_id.str.len() > 5]
    info.update({"energy_rows": int(len(out)), "naics": {p: int(out.naics.str.startswith(p).sum()) for p in NAICS_PREFIX},
                 "year_min": int(out.year.min()) if len(out) else None, "year_max": int(out.year.max()) if len(out) else None,
                 "has_nature_col": bool(c_nature), "has_event_code_col": bool(c_evcode),
                 "top_titles": out.title.value_counts().head(25).to_dict(), "top_nature": out.nature.value_counts().head(25).to_dict(),
                 "by_year": {int(k): int(v) for k, v in out.year.value_counts().sort_index().items()}})
    return out, info


def load_hl(path, workdir):
    """备选：PHMSA 危险液体事故库（zip 内单个 txt，制表符分隔）。标签沿用 D5 的 8 个原因类与代价矩阵。"""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".txt")]
        if not names:
            return None, {"error": f"zip 内无 txt：{z.namelist()[:5]}"}
        raw = z.read(names[0])
    d = _read_csv_any(io.BytesIO(raw), sep="\t", quoting=3)
    c_rep, c_yr, c_cause, c_narr = (find_col(d, ("reportnumber", "reportno")), find_col(d, ("iyear", "year")),
                                    find_col(d, ("cause", "causefailure")), find_col(d, ("narrative",)))
    info = {"raw_rows": int(len(d)), "columns": list(d.columns), "member": names[0]}
    if not all((c_rep, c_yr, c_cause, c_narr)):
        return None, {**info, "error": "缺少关键列（报告号 / 年份 / 原因 / 叙述）"}
    d = d[d[c_cause].isin(m.CLASSES) & d[c_narr].fillna("").str.strip().ne("") & d[c_yr].fillna("").str.strip().str.fullmatch(r"\d{4}")]
    out = pd.DataFrame({"sample_id": "PHMSA-HL-" + d[c_yr].str.strip() + "-" + d[c_rep].fillna("").str.strip(),
                        "date": d[c_yr].str.strip(), "year": d[c_yr].str.strip().astype(int), "title": d[c_cause],
                        "narrative": d[c_narr].fillna("").str.strip(), "nature": "", "naics": "", "region": ""})
    out = out[out.sample_id.str.len() > 12]
    info.update({"eligible_rows": int(len(out)), "by_year": {int(k): int(v) for k, v in out.year.value_counts().sort_index().items()}})
    return out, info


# ------------------------------------------------------------------ task
_NATURE_LIKE = re.compile(r"fractur|amputat|lacerat|burn|sprain|concuss|dislocat|punctur")
_MECH_LIKE = re.compile(r"fall|struck|caught|exposure|transport|highway|overexert|electric|fire")


def choose_label_source(d):
    """→ ("nature" | "event", 依据)。有 NatureTitle 就用它；否则看 EventTitle 的取值更像伤害性质还是事件机制。"""
    if "nature" in d.columns and d.nature.ne("").mean() > 0.5:
        return "nature", f"存在 NatureTitle 列且 {d.nature.ne('').mean():.0%} 非空（伤害性质）"
    tt = " ".join(d.title.str.lower().head(3000))
    a, b = len(_NATURE_LIKE.findall(tt)), len(_MECH_LIKE.findall(tt))
    return ("nature", f"无 NatureTitle 列；EventTitle 取值更像伤害性质（命中 {a} vs {b}）") if a >= b else \
           ("event", f"无 NatureTitle 列；EventTitle 取值更像事件机制（命中 {b} vs {a}）")


def _compile(rules):
    return [(c, [re.compile(p) for p in pats]) for c, _, pats in rules]


def label_text(texts, rules, k_other):
    """标签字段的取值 → 类别下标：各类命中的词干个数取最大（并列取规则顺序靠前者）；全不命中 = OTHER。"""
    comp = _compile(rules)
    out = []
    for t in texts:
        s = str(t).lower()
        sc = [(sum(1 for p in pats if p.search(s)), -i, c) for i, (c, pats) in enumerate(comp)]
        best = max(sc)
        out.append(best[2] if best[0] > 0 else k_other)
    return np.array(out)


def label_code(codes, prefixes, k_other):
    """Event 数字代码 → 类别下标：按代码字符串的前缀匹配（先到先得），全不命中 = OTHER。"""
    out = []
    for c in codes:
        s = re.sub(r"\.0$", "", str(c).strip())
        out.append(next((i for i, pats in enumerate(prefixes) if any(s.startswith(p) for p in pats)), k_other))
    return np.array(out)


def stem_hit(texts, ys, stems):
    """输入前 300 词里是否出现真实类别的词干；stems = {类别下标: 词干列表}（不在其中的类别记 0）。"""
    comp = {c: [re.compile(p) for p in pats] for c, pats in stems.items()}
    return np.array([int(yy in comp and any(p.search(str(t).lower()) for p in comp[yy])) for t, yy in zip(texts, ys)])


def cmatrix(k, threat, k_miss=K_MISS):
    C = np.ones((k, k))
    np.fill_diagonal(C, 0.0)
    for y in threat:
        for p in range(k):
            if p in threat and p != y:
                C[y, p] = 0.5
            elif p not in threat:
                C[y, p] = k_miss
    return C


def full_probs(P, classes, k):
    out = np.full((P.shape[0], k), 1e-6)
    for j, c in enumerate(classes):
        out[:, int(c)] = P[:, j]
    return out / out.sum(1, keepdims=True)


def fit_lr(X, y, k):
    """与主评估 p11.fit_lr 相同的流程：训练子集内 3 折按 NLL 选正则强度与类别加权。"""
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(y)
    best, best_nll = (1.0, None), np.inf
    for cand in m._HP_GRID:
        nll = []
        for tr, va in m._splits(y):
            if len(np.unique(y[tr])) < 2:
                continue
            md = LogisticRegression(C=cand[0], class_weight=cand[1], max_iter=3000).fit(X[tr], y[tr])
            P = full_probs(md.predict_proba(X[va]), md.classes_, k)
            nll.append(-np.log(np.clip(P[np.arange(len(va)), y[va]], 1e-9, None)).mean())
        if nll and np.mean(nll) < best_nll:
            best, best_nll = cand, float(np.mean(nll))
    return LogisticRegression(C=best[0], class_weight=best[1], max_iter=3000).fit(X, y)


def metrics(y, P, C, threat):
    k = C.shape[0]
    P = P / P.sum(1, keepdims=True)
    yh = np.argmin(P @ C, 1)
    Pp = np.clip(P, 1e-9, None)
    f1 = []
    for c in range(k):
        tp = int(((yh == c) & (y == c)).sum())
        if (y == c).sum() == 0:
            f1.append(np.nan)
            continue
        pr, rc = tp / max((yh == c).sum(), 1), tp / (y == c).sum()
        f1.append(0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    thr = np.isin(y, list(threat))
    return {"cost": float(C[y, yh].mean() / C.max()), "acc_bayes": float((yh == y).mean()), "macro_f1_bayes": float(np.nanmean(f1)),
            "threat_miss_rate": float((~np.isin(yh[thr], list(threat))).mean()) if thr.any() else np.nan,
            "nll": float(-np.log(Pp[np.arange(len(y)), y]).mean()),
            "brier": float(((P - np.eye(k)[y]) ** 2).sum(1).mean())}


def rule_probs(texts, rules, k):
    """零训练规则基线：各类词干在叙述中的出现次数 → softmax（与 D5 的 rule lexicon 同口径）。"""
    comp = _compile(rules)
    S = np.array([[sum(len(p.findall(str(t).lower())) for p in pats) for _, pats in comp] + [0.0] * (k - len(comp)) for t in texts], dtype=float)
    E = np.exp(S - S.max(1, keepdims=True))
    return E / E.sum(1, keepdims=True)


def _strat(df, n, seed):
    return df.groupby("y", group_keys=False).apply(lambda g: g.sample(max(1, min(len(g), round(n * len(g) / max(len(df), 1)))), random_state=seed))


def assemble(d, classes, short, threat, stems, label_fn, T=None):
    """清洗 → 去重 → 合并过小类 → 按年 OOT 切分（T 给定时直接用，否则自动选最近的、能凑满测试数的年份起点）。返回 (全量合格表, 切分后的 frame, 统计)。"""
    k = len(classes)
    d = d[d.narrative.str.split().str.len() >= MIN_WORDS].copy()
    n_before = len(d)
    d["state"] = d.narrative.map(m._state)
    d = d[~d.state.duplicated(keep="first")].reset_index(drop=True)
    d["nw_full"] = d.narrative.str.split().str.len()
    d["y"] = label_fn(d)
    small = [c for c in range(k - 1) if (d.y == c).sum() < MIN_CLASS_TOTAL]
    if small:
        d.loc[d.y.isin(small), "y"] = k - 1
    yrs = sorted(d.year.unique().tolist())
    cand = [t for t in yrs if (d.year >= t).sum() >= N_TEST]
    if T is None:
        T = max(cand) if cand else yrs[max(0, len(yrs) - 2)]
    T = int(T)
    test_all, pool_all = d[d.year >= T], d[d.year < T]
    test, pool = _strat(test_all, min(N_TEST, len(test_all)), cfg.GLOBAL_SEED), _strat(pool_all, min(N_POOL, len(pool_all)), cfg.GLOBAL_SEED)
    frame = pd.concat([test.assign(split="test"), pool.assign(split="pool")]).reset_index(drop=True)
    frame["stem_hit"] = stem_hit(frame.state, frame.y.to_numpy(int), stems)
    return d, frame, {"T": int(T), "n_kept_words": int(n_before), "n_dup": int(n_before - len(d)), "n_eligible": int(len(d)),
                      "n_test_all": int(len(test_all)), "n_pool_all": int(len(pool_all)), "n_test": int(len(test)), "n_pool": int(len(pool)),
                      "merged_small_classes": [classes[c] for c in small], "test_full": bool((d.year >= T).sum() >= N_TEST),
                      "train_years": f"{int(d.year.min())}–{T - 1}", "test_years": f"{T}–{int(d.year.max())}"}


def smoke(frame, k, threat, rules):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    pool, test = frame[frame.split == "pool"], frame[frame.split == "test"]
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=50000, sublinear_tf=True)
    Xp = hstack([w.fit_transform(pool.state), c.fit_transform(pool.state)]).tocsr()
    Xt = hstack([w.transform(test.state), c.transform(test.state)]).tocsr()
    ypo, yte = pool.y.to_numpy(int), test.y.to_numpy(int)
    C = cmatrix(k, threat)
    rows = [{"method": "rule lexicon (n=0)", "n_train": 0, "seed": 0, **metrics(yte, rule_probs(test.state, rules, k), C, threat)}] if rules else []
    for n in SMOKE_SIZES:
        for seed in SEEDS:
            ii = pool.index.get_indexer(m._sub(pool, n, seed).index)
            lr = fit_lr(Xp[ii], ypo[ii], k)
            rows.append({"method": f"tfidf+LR (n={n})", "n_train": int(len(ii)), "seed": seed, "hp_C": lr.C, "hp_cw": lr.class_weight,
                         **metrics(yte, full_probs(lr.predict_proba(Xt), lr.classes_, k), C, threat)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ report
def md_table(df, floatfmt="{:.4f}"):
    df = df.copy()
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path, ctx):
    classes, short, threat, k = ctx["classes"], ctx["short"], ctx["threat"], len(ctx["classes"])
    d, frame, st, info, sm = ctx["d"], ctx["frame"], ctx["st"], ctx["info"], ctx["sm"]
    te = frame[frame.split == "test"]
    mid = (f"能源行业 NAICS {'/'.join(NAICS_PREFIX)} 子集 {info.get('energy_rows')}" if info.get("energy_rows") is not None
           else f"标签合格 {info.get('eligible_rows')}")
    lines = [f"# D6 数据集体检报告（{ctx['src_name']}）", "",
             f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}；状态：**仅体检，未跑任何 LLM / 4B 推理，等待项目组审批**", "",
             "## 1. 来源 / 跨度 / 行数 / 切分",
             f"- 来源：`{ctx['src_url']}`",
             f"- 下载：`{json.dumps(ctx['dl'], ensure_ascii=False)}`",
             f"- 标签来源：**{ctx['label_source']}** —— {ctx['label_why']}",
             f"- 原始行数 {info.get('raw_rows')} → {mid} → 叙述 ≥ {MIN_WORDS} 词 {st['n_kept_words']} → 完全相同叙述去重 −{st['n_dup']}"
             f" → **合格 {st['n_eligible']} 条**（年份 {int(d.year.min())}–{int(d.year.max())}）",
             f"- 分年份行数：`{info.get('by_year')}`" + (f"；NAICS 前缀计数：`{info.get('naics')}`" if info.get("naics") else ""),
             f"- 切分（严格 Out-of-Time）：测试 = 年份 ≥ {st['T']} 的全体 {st['n_test_all']} 条中按类别比例抽 **{st['n_test']}** 条；"
             f"训练池 = 年份 < {st['T']} 的全体 {st['n_pool_all']} 条中按类别比例抽 **{st['n_pool']}** 条；GLOBAL_SEED={cfg.GLOBAL_SEED}",
             f"- 合并进 OTHER 的过小类（总数 < {MIN_CLASS_TOTAL}）：{st['merged_small_classes'] or '无'}"
             + ("" if st["test_full"] else "；**注意：没有任何年份起点能凑满 200 条测试样本，测试集偏小**")]
    g = st.get("gate") or {}
    if ctx["scheme"] == "event_code":
        lines += [f"- 年份范围限定：只用 2015–{YEAR_MAX_EVENT} 年；剔除 {st.get('n_dropped_year_gt', 0)} 条 {YEAR_MAX_EVENT + 1} 年及以后的记录"
                  f"（OSHA 自 {YEAR_MAX_EVENT + 1} 年起更换了 Event 编码词表，跨年无法对齐）、{st.get('n_dropped_no_event_code', 0)} 条无 Event 代码的记录",
                  f"- 切分年份：训练池 {st['train_years']}（分层抽 {st['n_pool']}）→ 测试 {st['test_years']}（分层抽 {st['n_test']}）"]
    if g:
        lines += [f"- **预注册门判定：{'通过' if g.get('pass') else '未通过'}** —— 类别数 {g.get('n_classes')}（要求 ≥ {GATE_MIN_CLASSES}）；"
                  f"每类最少 test {g.get('min_per_class_test')} / pool {g.get('min_per_class_pool')}（要求各 ≥ {GATE_MIN_PER_CLASS}）；"
                  f"合格 {g.get('n_eligible')}（要求 ≥ {GATE_MIN_ELIGIBLE}）；测试 {g.get('n_test')}（要求 ≥ {GATE_MIN_TEST}）"]
    lines += ["", "## 2. 类别分布", ""]
    cnt = pd.DataFrame({"class": classes, "short": short, "threat": ["是" if i in threat else "" for i in range(k)],
                        "eligible": [(d.y == i).sum() for i in range(k)], "test_all(年≥T)": [(d[d.year >= st["T"]].y == i).sum() for i in range(k)],
                        "pool_all(年<T)": [(d[d.year < st["T"]].y == i).sum() for i in range(k)],
                        "test": [(te.y == i).sum() for i in range(k)], "pool": [(frame[frame.split == "pool"].y == i).sum() for i in range(k)],
                        "test_share": [float((te.y == i).mean()) for i in range(k)]})
    lines += [md_table(cnt, "{:.3f}"), ""]
    if ctx["scheme"] == "event_code":
        pref = ctx["prefixes"]
        lines += [f"高危类（漏判代价 5）：{'、'.join(classes[i] for i in sorted(threat))}；占合格样本 **{float(d.y.isin(list(threat)).mean()):.1%}**"
                  f"（测试集 {float(te.y.isin(list(threat)).mean()):.1%}，训练池 {float(frame[frame.split == 'pool'].y.isin(list(threat)).mean()):.1%}）", "",
                  "类别定义（标签 = 结构化的 Event 数字代码按前缀归并，不使用文本正则）：", ""]
        lines += [f"- **{classes[i]}**{'（高危）' if i in threat else ''}：Event 代码前缀 `{' / '.join(p + '*' for p in pref[i])}`" for i in range(len(pref))] + \
                 [f"- **{classes[-1]}**：其余全部代码（含 60* / 63* / 65* 设备接触、7* 过度用力、1* 暴力与咬伤、9* 无法归类等）"]
        oth = d[d.y == len(classes) - 1]
        comp = oth.label_field.str.split().str[0].str[:2].value_counts()
        lines += ["", f"OTHER 的代码前缀构成（合格样本，共 {len(oth)} 条）：`" + json.dumps({f"{p2}*": int(v) for p2, v in comp.items()}) + "`", ""]
        bt = pd.crosstab(d.y, d.year).reindex(index=range(len(classes)), fill_value=0)
        bt.insert(0, "class", [short[i] for i in bt.index])
        lines += ["分年份类别计数（合格样本）：", "", md_table(bt, "{:.0f}"), "",
                  "用于“关键词直出率”与零训练规则基线的词干（由项目组拟定，**须经审核**；不参与打标签）：", ""]
        lines += [f"- **{classes[c]}**：{desc}；词干 `{pats}`" for c, desc, pats in ctx["rules"]]
    elif ctx["rules"]:
        lines += ["类别定义（各类按命中的词干个数取最大，并列取靠前者；全不命中 = OTHER）：", ""]
        lines += [f"- **{classes[c]}**：{desc}；词干 `{pats}`" for c, desc, pats in ctx["rules"]] + [f"- **{classes[-1]}**：以上均未命中"]
    else:
        lines += ["- 备选库 PHMSA-HL：标签 = CAUSE 字段精确匹配 D5 的 8 个原因类"]
    lines += ["", "## 3. 叙述词数分位与截断比例", ""]
    wf, fs = d.nw_full.describe(percentiles=[.05, .25, .5, .75, .9, .95]), frame.state.str.split().str.len()
    lines += [f"- 全量合格叙述词数：min {wf['min']:.0f} / P5 {wf['5%']:.0f} / P25 {wf['25%']:.0f} / 中位 {wf['50%']:.0f} / P75 {wf['75%']:.0f} / P90 {wf['90%']:.0f} / P95 {wf['95%']:.0f} / max {wf['max']:.0f}",
              f"- 截断到前 {MAX_WORDS} 词的比例：全量 {float((d.nw_full > MAX_WORDS).mean()):.1%}；切分后 test {float((te.nw_full > MAX_WORDS).mean()):.1%} / pool {float((frame[frame.split == 'pool'].nw_full > MAX_WORDS).mean()):.1%}",
              f"- 切分后输入词数中位：test {float(fs[frame.split == 'test'].median()):.0f} / pool {float(fs[frame.split == 'pool'].median()):.0f}", "",
              "## 4. 关键词直出率（输入前 300 词里出现真实类别的词干）", ""]
    has = [i for i in range(k) if i in ctx["stems"]]
    hk = pd.DataFrame({"class": [classes[i] for i in has], "test_n": [(te.y == i).sum() for i in has],
                       "test_hit_rate": [float(te[te.y == i].stem_hit.mean()) if (te.y == i).any() else np.nan for i in has]})
    non = te[te.y.isin(has)]
    lines += [md_table(hk, "{:.3f}"),
              f"- 有词干定义的类别（不含 OTHER）测试样本整体直出率：**{float(non.stem_hit.mean()):.1%}**（n={len(non)}）；未直出 {int((non.stem_hit == 0).sum())} 条",
              "- 说明：词干较通用（如 head / fall / cut / fire / contact），该指标只作“词法捷径有多容易”的粗略上界参考", "",
              "## 5. 代价矩阵依据（待审）", ""] + [f"- {r}" for r in ctx["rationale"]] + ["", "```", str(cmatrix(k, threat)), "```", ""]
    lines += ["## 6. TF-IDF+LR 冒烟基准（仅文本基线；3 种子）", ""]
    if len(sm):
        agg = sm.groupby("method").agg(cost_mean=("cost", "mean"), cost_std=("cost", "std"), acc_bayes=("acc_bayes", "mean"),
                                       macro_f1_bayes=("macro_f1_bayes", "mean"), threat_miss_rate=("threat_miss_rate", "mean"),
                                       nll=("nll", "mean"), brier=("brier", "mean"), nll_std=("nll", "std")).reset_index()
        lines += [md_table(agg, "{:.4f}"), "", f"逐种子：见 `d6_smoke_tfidf.csv`（共 {len(sm)} 行）；零训练规则行仅在 OSHA 口径下提供", ""]
    else:
        lines += ["（备选库未配置冒烟基准）", ""]
    lines += ["## 7. 待审事项与风险", "",
              (f"1. 标签 = Event 数字代码前缀（本次用：{ctx['label_source']}），逐条映射见 `d6_label_map.csv`（取值 = 代码 + 官方标题）；"
               f"请重点核对：① 第 2 节 OTHER 的构成里是否有应当单列的机制（如 60* 设备接触 {int(d.label_field.str.startswith(('60',)).sum())} 条、63* 撞上物体）；"
               f"② 第 2 节列出的关键词词干是否合理（它们不参与打标签，只用于直出率与规则基线）；③ 高危集的选取依据。"
               if ctx["scheme"] == "event_code" else
               f"1. 标签来自结构化字段的词干归并（本次用：{ctx['label_source']}），映射表见 `d6_label_map.csv`；请重点核对是否有个别高频原始取值被归错类"
               + ("；若另一列（NatureTitle / EventTitle）才应当作标签，请指明后重跑本脚本即可。" if ctx["source_kind"] == "osha" else "。")),
              "2. 叙述中常直接写明类别（见第 4 节），任务只能表述为“事故叙述的自动分诊”，不能表述为事发前预测。",
              "3. 训练池跨多年份、测试为最近年份，可能存在报告口径漂移；这是有意的 Out-of-Time 设计，但会在结果里如实报告分年份表现。",
              "4. 多名员工同事故的重复叙述已按“完全相同文本只留一条”去掉；措辞略有差异的近似重复未处理。",
              "5. 是否满足开跑 4B 推理的条件由项目组裁定；审批前不会启动任何 D6 推理。", "",
              "预注册门（供裁定参考）：≥ 6 类且每类 test / pool 各 ≥ 5；合格样本 ≥ 600；测试 ≥ 180。", "",
              "## 8. 原始标签取值 → 类别 映射（出现频次最高的 40 个取值）", ""]
    lm = d.groupby(["label_field", "y"]).size().rename("n").reset_index().sort_values("n", ascending=False)
    lm["class"] = lm.y.map(dict(enumerate(classes)))
    lines += [md_table(lm.rename(columns={"label_field": "label_field_value"}).head(40)[["label_field_value", "class", "n"]], "{:.0f}"), ""]
    other = "EventTitle" if ctx["label_source"].startswith("NatureTitle") else "NatureTitle"
    other_vals = info.get("top_titles") if other == "EventTitle" else info.get("top_nature")
    if other_vals:
        lines += [f"另一列 {other} 的取值（供核对是否应改用它作标签）：`" + json.dumps(other_vals, ensure_ascii=False) + "`", ""]
    lines += ["## 9. 测试集叙述样例（每类 1 条，前 160 字符）", ""]
    for i in range(k):
        g = te[te.y == i]
        if len(g):
            r = g.iloc[0]
            lines.append(f"- **{classes[i]}**（{r.sample_id}，{r.date}；标签字段 = {str(r.label_field)[:60]}）：{str(r.state)[:160]}…")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ main
def run(fixture, out_dir, scheme="event_code"):
    os.makedirs(out_dir, exist_ok=True)
    t0, logs = time.time(), []
    if fixture:
        d, info = load_osha(fixture)
        if d is None:
            print(f"D6_BUILD_FAILED {info.get('error')}", flush=True)
            return 2
        src_name, src_url, dl, source_kind = f"fixture {os.path.basename(fixture)}", fixture, {}, "osha"
    else:
        osha_zip = os.path.join(cfg.DATA_RAW, "osha", os.path.basename(URL_OSHA))
        osha_csv, d = os.path.join(cfg.DATA_RAW, "osha", "severeinjury.csv"), None
        dl = download(URL_OSHA, osha_zip)
        if "error" not in dl:
            try:                                   # 官方整包是 zip（内含单个 csv）→ 就地解压成 csv 供建表
                with zipfile.ZipFile(osha_zip) as z:
                    member = sorted((x for x in z.namelist() if x.lower().endswith(".csv")), key=lambda x: x)[-1]
                    with z.open(member) as src, open(osha_csv, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                dl.update(member=member, csv_bytes=os.path.getsize(osha_csv))
            except Exception as e:  # noqa: BLE001
                dl = {"error": f"解压失败：{e!r}"[:200]}
        if "error" in dl:
            info, logs = {"error": dl["error"]}, [f"OSHA 下载失败：{dl['error']}，降级 PHMSA-HL"]
        else:
            d, info = load_osha(osha_csv)
            if d is None or len(d) < MIN_ROWS:
                logs = [f"OSHA 不可用或合格样本不足（{0 if d is None else len(d)} 条 < {MIN_ROWS}）：{info.get('error', '')}，降级 PHMSA-HL"]
                d = None
        if d is not None:
            src_name, src_url, source_kind = "OSHA Severe Injury Reports · 能源行业子集", URL_OSHA, "osha"
        else:
            z = os.path.join(cfg.DATA_RAW, "phmsa_hl", os.path.basename(URL_HL))
            dl2 = download(URL_HL, z)
            d, info = load_hl(z, out_dir) if "error" not in dl2 else (None, {"error": dl2["error"]})
            if d is None:
                print("\n".join(logs) + f"\nD6_BUILD_FAILED {info.get('error')}", flush=True)
                return 2
            src_name, src_url, source_kind = "PHMSA Hazardous Liquid Accidents（备选）", URL_HL, "hl"
            dl = {"osha": dl, "hl": dl2}
    for x in logs:
        log(x)
    if scheme == "event_code" and not info.get("has_event_code_col"):
        log("输入没有 Event 数字代码列：退回旧的 NatureTitle 口径")
        scheme = "nature"
    log(f"{src_name}：{len(d)} 条进入清洗（{time.time() - t0:.0f} s）")
    n_year_drop, T_split, scheme_info = 0, None, {}
    if source_kind == "osha" and scheme == "event_code":
        n_year_drop = int((d.year > YEAR_MAX_EVENT).sum())          # 2024 年起编码词表更换，不跨断层
        n_nocode = int(d.event_code.eq("").sum())
        d = d[(d.year <= YEAR_MAX_EVENT) & d.event_code.ne("")].copy()
        scheme_info = {"n_dropped_year_gt": n_year_drop, "year_max_used": int(d.year.max()) if len(d) else None,
                       "n_dropped_no_event_code": n_nocode}
        log(f"仅保留 {int(d.year.min())}–{YEAR_MAX_EVENT} 年：剔除 {n_year_drop} 条（编码断层之后）、{n_nocode} 条（无 Event 代码），余 {len(d)} 条")
    if source_kind == "osha":
        if scheme == "event_code":
            spec = EVENT_CODE
            classes, short, threat, rules, rationale = spec["classes"], spec["short"], spec["threat"], spec["rules"], spec["rationale"]
            stems = {c: pats for c, _, pats in rules}
            d = d.assign(label_field=d.event_code + " " + d.title.str.strip().str[:50])
            prefixes = spec["prefixes"]
            label_fn = lambda x: label_code(x.event_code, prefixes, len(classes) - 1)  # noqa: E731
            label_source = "Event 数字代码前缀（OIICS 事件机制；仅 2015–2023）"
            why = "按项目组指定的代码前缀归为 8 类，不使用字符串正则；2024 年起 OSHA 更换编码词表，故不跨断层"
            T_split = T_EVENT
        else:
            mode, why = choose_label_source(d)
            spec = NATURE if mode == "nature" else EVENT
            classes, short, threat, rules, rationale = spec["classes"], spec["short"], spec["threat"], spec["rules"], spec["rationale"]
            stems = {c: pats for c, _, pats in rules}
            use_nature = mode == "nature" and "nature" in d.columns and d.nature.ne("").mean() > 0.5
            if use_nature:   # NatureTitle 为空的行没有该字段的编码，不能用 EventTitle 顶替（事件机制 ≠ 伤害性质）→ 直接剔除并记录条数
                n_drop = int(d.nature.eq("").sum())
                d, why = d[d.nature.ne("")].copy(), f"{why}；NatureTitle 为空的 {n_drop} 行剔除（标签未知，不用 EventTitle 顶替）"
            d = d.assign(label_field=d.nature if use_nature else d.title)
            label_fn = lambda x: label_text(x.label_field, rules, len(classes) - 1)  # noqa: E731
            label_source = f"{'NatureTitle（伤害性质）' if mode == 'nature' else 'EventTitle（事件机制，OIICS 口径）'}"
    else:
        classes, short, threat, rules, rationale = list(m.CLASSES), list(m.SHORT), set(m.INTEGRITY), None, RATIONALE_HL
        stems = dict(m.RULES["rule classname"])
        d = d.assign(label_field=d.title)
        label_fn = lambda x: x.label_field.map({c: i for i, c in enumerate(classes)}).astype(int)  # noqa: E731
        label_source, why = "CAUSE 字段精确匹配 D5 的 8 个原因类", ""
    log(f"标签来源：{label_source} —— {why}")
    d, frame, st = assemble(d, classes, short, threat, stems, label_fn, T=T_split)
    st.update(scheme_info)
    # 预注册门：≥ 6 类且每类 test / pool 各 ≥ 5；合格 ≥ 600；测试 ≥ 180
    n_by = frame.groupby(["split", "y"]).size().unstack(0).reindex(columns=["test", "pool"], fill_value=0)
    n_cls = int((d.y.value_counts() >= 1).sum())
    gate = {"n_classes": n_cls, "min_per_class_test": int(n_by["test"].min()), "min_per_class_pool": int(n_by["pool"].min()),
            "n_eligible": int(st["n_eligible"]), "n_test": int(st["n_test"])}
    gate["pass"] = bool(n_cls >= GATE_MIN_CLASSES and gate["min_per_class_test"] >= GATE_MIN_PER_CLASS and gate["min_per_class_pool"] >= GATE_MIN_PER_CLASS
                        and gate["n_eligible"] >= GATE_MIN_ELIGIBLE and gate["n_test"] >= GATE_MIN_TEST)
    st["gate"] = gate
    log(f"预注册门：{'通过' if gate['pass'] else '未通过'} {gate}")
    sm = smoke(frame, len(classes), threat, rules)
    frame.to_csv(os.path.join(out_dir, "d6_frame.csv"), index=False)
    sm.to_csv(os.path.join(out_dir, "d6_smoke_tfidf.csv"), index=False)
    d.groupby(["label_field", "y"]).size().rename("n").reset_index().assign(cls=lambda x: x.y.map(dict(enumerate(classes)))).rename(
        columns={"label_field": "raw_label", "y": "y"}).to_csv(os.path.join(out_dir, "d6_label_map.csv"), index=False)
    ctx = dict(src_name=src_name, src_url=src_url, dl=dl, info=info, d=d, frame=frame, st=st, classes=classes, short=short, threat=threat,
               rules=rules, rationale=rationale, stems=stems, sm=sm, source_kind=source_kind, label_source=label_source, label_why=why,
               scheme=scheme, prefixes=EVENT_CODE["prefixes"] if scheme == "event_code" else None)
    json.dump({"source": src_name, "url": src_url, "download": dl,
               "source_info": {k: v for k, v in info.items() if k not in ("top_titles", "top_nature")},
               "label_source": label_source, "label_source_reason": why, "label_scheme": scheme, "gate": st.get("gate"),
               "threat_share_eligible": float(d.y.isin(list(threat)).mean()) if len(d) else None, "top_titles": info.get("top_titles"), "top_nature": info.get("top_nature"),
               "classes": list(classes), "short": list(short), "threat_classes": [short[i] for i in sorted(threat)],
               "cost": cmatrix(len(classes), threat).tolist(), "rationale": rationale, "split": st, "n_words_input": MAX_WORDS,
               "min_words": MIN_WORDS, "train_sizes_smoke": list(SMOKE_SIZES), "seeds": list(SEEDS),
               "status": "AUDIT_ONLY_WAITING_FOR_REVIEW", "built_at": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(out_dir, "d6_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    write_report(os.path.join(out_dir, "d6_audit_report.md"), ctx)
    print(f"\n===== D6 体检：{src_name} | 标签来源 = {label_source} =====")
    print(f"合格 {st['n_eligible']} 条 | T={st['T']} | test {st['n_test']} / pool {st['n_pool']} | 类别数 {len(classes)} | 高危类 {[short[i] for i in sorted(threat)]}")
    print(frame.groupby(["split", "y"]).size().unstack(0).rename(index=dict(enumerate(short))).to_string())
    print(f"预注册门：{'通过' if st.get('gate', {}).get('pass') else '未通过'} {st.get('gate')} | 高危占比 {float(d.y.isin(list(threat)).mean()):.1%}")
    if len(sm):
        print(sm.groupby("method")[["cost", "acc_bayes", "macro_f1_bayes", "threat_miss_rate", "nll"]].mean().round(4).to_string())
    print(f"报告：{os.path.join(out_dir, 'd6_audit_report.md')}（{time.time() - t0:.0f} s）")
    print("D6_AUDIT_DONE WAITING_FOR_REVIEW", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default="", help="本地 CSV 路径：不下载，直接走完整流程（离线自测 / 复算）")
    ap.add_argument("--out", default=os.path.join(cfg.RUNS_DIR, "dataset_d6"))
    ap.add_argument("--scheme", default="event_code", choices=("event_code", "nature"), help="OSHA 标签口径：Event 代码前缀（默认）/ 旧 NatureTitle")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    rc = run(a.fixture, a.out, a.scheme)
    print(f"EXIT={rc}")
    sys.exit(rc)
