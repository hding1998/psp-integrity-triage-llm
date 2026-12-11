# -*- coding: utf-8 -*-
"""TriDec-Elec 全局配置：路径、随机种子、端点、代价矩阵。
所有阶段脚本统一从此导入，禁止在别处硬编码。"""
import os

# ---------------------------------------------------------------- 路径
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_tabpfn_token() -> None:
    """从项目根 tabpfn.key 加载 TabPFN License Token（*.key 已 .gitignore 隔离），
    并默认启用国内 HF 镜像加速权重下载；不覆盖已有环境变量。"""
    key_path = os.path.join(ROOT, "tabpfn.key")
    if os.path.exists(key_path):
        with open(key_path, "r", encoding="utf-8") as f:
            token = f.read().strip()
        if token:
            os.environ.setdefault("TABPFN_TOKEN", token)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


_load_tabpfn_token()

DATA_DIR = os.path.join(ROOT, "data")
DATA_RAW = os.path.join(DATA_DIR, "raw")
DATA_PROCESSED = os.path.join(DATA_DIR, "processed")
RUNS_DIR = os.path.join(ROOT, "runs")
CKPT_DIR = os.path.join(RUNS_DIR, "checkpoints")
PRED_DIR = os.path.join(RUNS_DIR, "predictions")
STATS_DIR = os.path.join(RUNS_DIR, "stats_tables")
PILOT_DIR = os.path.join(RUNS_DIR, "pilot_gate1")
FIG_DIR = os.path.join(ROOT, "figures")
KEY_FILE = os.path.join(ROOT, "key.txt")

for _d in (DATA_PROCESSED, CKPT_DIR, PRED_DIR, STATS_DIR, PILOT_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------- 随机种子
SEEDS = [42, 123, 2024]          # 主实验 3 seeds
D3_CURVE_SEEDS = [42, 123, 2024, 7, 99]  # D3 少样本曲线 5 seeds
GLOBAL_SEED = 42

# ---------------------------------------------------------------- 端点
OLLAMA_BASE = "http://127.0.0.1:11434"
PROXY_URL = "http://127.0.0.1:7890"
DEEPSEEK_BASE = "https://api.deepseek.com"
# System-2 云端模型：官方当前在售两款（短名 → API 模型名，首项为主模型）。
# 旧名 deepseek-chat 仅为兼容别名（实测被路由到 flash），不再使用，避免服务端静默改路由。
DEEPSEEK_MODELS = {"v4pro": "deepseek-v4-pro", "flash": "deepseek-flash"}
DEEPSEEK_MODEL = DEEPSEEK_MODELS["v4pro"]
# 官方刊例价（USD / 1M tokens，缓存未命中，按高峰时段保守取值；闲时为其一半）
DEEPSEEK_PRICES = {"deepseek-v4-pro": (1.32, 3.96), "deepseek-flash": (0.30, 1.20)}
# 两款均为推理型模型：默认思考模式单条需数千 token（实测 4096 仍大量截断、正文为空），
# 正式 System-2 对照关闭思考；思考模式仅作消融（think=True 时单独放开预算与超时）。
DEEPSEEK_THINKING = {"type": "disabled"}
DEEPSEEK_THINK_MAX_TOKENS = 8192

# Ollama 模型名
M_S1_SMALL = "tev1:0.8b"   # 0.8B 边缘 System-1
M_S1_LARGE = "tev1:latest"  # 4B 同底座 System-1
M_GEN_4B = "qwen3.5:4b"    # 同底座 4B 生成式对照

# ---------------------------------------------------------------- 超时与重试
HTTP_TIMEOUT_S1 = 300.0     # /v1/systemone 单请求超时（4B CPU 单题 ~46 s，留足余量）
HTTP_TIMEOUT_GEN = 600.0    # 生成式 CoT 较长
HTTP_TIMEOUT_DS = 120.0
HTTP_TIMEOUT_DS_THINK = 900.0  # 思考模式单条可达数千 token（v4-pro 实测 ~100 s/4096 tok）
MAX_RETRY = 3
RETRY_BACKOFF_S = 5.0
HTTP_TIMEOUT_S1_LARGE = 900.0  # 4B CPU 推理尾部（实测中位 ~90 s，机器抢占时可超 300 s）
# 服务中断保护：连续 N 条失败判定为 Ollama/网络/额度中断而非样本问题，中止本轮；
# 之后按固定间隔从断点自动重试（失败记录不写入"已完成"，重跑时自动补算）
ABORT_AFTER_CONSECUTIVE_ERRORS = 6
OUTAGE_RETRY_ATTEMPTS = 8
OUTAGE_WAIT_S = 600

# ---------------------------------------------------------------- 类别空间
D1_CLASSES = ["Rapid_<4h", "Extended_4_24h", "Prolonged_>24h"]  # y = 0/1/2
D2_CLASSES = ["Stable", "Surge_Risk_7d"]                        # y = 0/1
D3_CLASSES = ["stable", "unstable"]                             # y = 0/1
D0_CLASSES = ["Normal", "PD", "LED", "HED", "T1", "T2", "T3"]   # y = 0..6

D0_LABEL_MAP = {
    "Normal": 0,
    "Partial_Discharge": 1,
    "Low_Energy_Discharge": 2,
    "High_Energy_Discharge": 3,
    "Low_Temp_Thermal": 4,
    "Medium_Temp_Thermal": 5,
    "High_Temp_Thermal": 6,
}

# ---------------------------------------------------------------- 非对称代价矩阵（行=真实 y，列=预测 ŷ）
# D1：将 >24h 误判为 <4h 代价 8；反向保守告警 1~2
COST_D1 = [
    [0, 1, 2],
    [3, 0, 1],
    [8, 3, 0],
]
# D2：漏报 7 天突增 = 10；误报巡检 = 1
COST_D2 = [
    [0, 1],
    [10, 0],
]
# D3：unstable 误判 stable = 5；反向 = 1
COST_D3 = [
    [0, 1],
    [5, 0],
]


def cost_d0(y_true: int, y_pred: int) -> float:
    """D0 分段代价：HED/T3 误判 Normal=10；其他故障误判 Normal=5；
    相邻放电/热等级混淆=1；其余错类=3。"""
    if y_true == y_pred:
        return 0.0
    if y_pred == 0:
        return 10.0 if y_true in (3, 6) else 5.0
    discharge = {1, 2, 3}
    thermal = {4, 5, 6}
    if (y_true in discharge and y_pred in discharge) or (
        y_true in thermal and y_pred in thermal
    ):
        return 1.0
    return 3.0


COST_MATRICES = {"D1": COST_D1, "D2": COST_D2, "D3": COST_D3, "D0": None}  # D0 用 cost_d0

# ---------------------------------------------------------------- 共形与升级
ALPHA_MAIN = 0.10
ALPHA_SENSITIVITY = [0.05, 0.15]
RHO_GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
LAMBDA_DS = 1.0  # 升级分 U_esc 中 K_DS 的权重

# ---------------------------------------------------------------- 原始文件
F_D1 = os.path.join(DATA_RAW, "DOE_OE417_events.csv")
F_D2 = os.path.join(DATA_RAW, "Lewis_et_al_2022_DGA_data.zip")
F_D3 = os.path.join(DATA_RAW, "UCI_Grid_Stability.csv")
F_D0 = os.path.join(DATA_RAW, "dga_bridge_2321.csv")
