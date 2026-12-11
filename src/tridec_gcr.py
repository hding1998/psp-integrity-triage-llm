# -*- coding: utf-8 -*-
"""TriDec-GCR：门控 + 代价感知的残差概念融合（迭代实验 1）。

全部参数严格只在独立校准集 D_cal 上确定，测试集不参与任何选择。

1. GatedResidualHead：以 [log P_S0, log P_S1, c_S1] 为候选特征，按 D_cal 内部 K 折
   交叉验证的（加权）NLL 同时选择特征组与正则强度，并用一致性规则门控——候选特征组必须在
   每一折上都优于纯 S0 特征才放行，否则退回 S0（规则可选 1se / 2se / consistency）。
   迭代实验 1e 实测：一致性规则在 13 个评估单元上 0 例显著负迁移；1-SE 规则会放行 D2 上的噪声融合。
2. CostAwareCalibrator：逐类对数权重 s，以"平滑真实非对称代价 + Brier"联合目标优化，
   在交叉拟合（折外）概率上拟合以避免乐观偏差。它只改变决策倾向，输出不作为校准概率。
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6

# 特征组：(S0, S1, 概念)
GROUPS = {"S0": (True, False, False), "S0+S1": (True, True, False),
          "S0+C": (True, False, True), "S0+S1+C": (True, True, True)}


def design(P0: np.ndarray, P1: np.ndarray = None, C: np.ndarray = None,
           mask=(True, True, True)) -> np.ndarray:
    parts = [np.log(np.clip(P0, EPS, 1.0))]
    if mask[1] and P1 is not None:
        parts.append(np.log(np.clip(P1, EPS, 1.0)))
    if mask[2] and C is not None and C.shape[1] > 0:
        parts.append(np.asarray(C, dtype=float))
    return np.hstack(parts)


def _folds(y: np.ndarray, k: int = 5, seed: int = 0, groups: np.ndarray = None) -> list:
    counts = np.bincount(np.asarray(y, dtype=int))
    k = int(min(k, counts[counts > 0].min()))
    k = max(k, 2)
    if groups is not None:
        # 分组交叉验证：折内验证时“没见过这个设备/时段”，模拟跨设备/跨时段测试条件
        from sklearn.model_selection import GroupKFold
        n_groups = len(np.unique(groups))
        if n_groups >= 2:
            k = min(k, n_groups)  # 组数不足时退化为留一组折（如 D2 校准集内仅 2–4 台设备）
            return list(GroupKFold(n_splits=k).split(np.zeros(len(y)), y, groups))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def _expand(raw: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.full((raw.shape[0], n_classes), 1e-6, dtype=float)
    out[:, classes.astype(int)] = raw
    return out / out.sum(axis=1, keepdims=True)


def weighted_nll(y: np.ndarray, P: np.ndarray, sw: np.ndarray = None) -> float:
    y = np.asarray(y, dtype=int)
    p = np.clip(P[np.arange(len(y)), y], EPS, 1.0)
    if sw is None:
        return float(-np.mean(np.log(p)))
    sw = np.asarray(sw, dtype=float)
    return float(-np.sum(sw * np.log(p)) / max(sw.sum(), EPS))


def _fit_lr(X: np.ndarray, y: np.ndarray, sw: np.ndarray, C: float, n_classes: int) -> LogisticRegression:
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit(X, y, sample_weight=sw)
    clf.n_classes_ = n_classes
    return clf


def _predict_lr(clf, X: np.ndarray) -> np.ndarray:
    return _expand(clf.predict_proba(X), clf.classes_, clf.n_classes_)


def cross_fit(X: np.ndarray, y: np.ndarray, sw: np.ndarray, C: float, folds: list,
              n_classes: int) -> np.ndarray:
    P = np.full((len(y), n_classes), np.nan)
    for tr, va in folds:
        clf = _fit_lr(X[tr], y[tr], sw[tr], C, n_classes)
        P[va] = _predict_lr(clf, X[va])
    return P


class GatedResidualHead:
    """CV 验证的模态有效性门控 + 正则化多项 LogisticRegression 残差头。"""

    def __init__(self, C_grid=(0.05, 0.2, 1.0), k: int = 5, seed: int = 42, one_se: bool = True,
                 groups=("S0", "S0+S1", "S0+C", "S0+S1+C"), rule: str = None):
        self.C_grid = tuple(C_grid)
        self.k, self.seed = k, seed
        self.rule = rule or "consistency"  # none | 1se | 2se | consistency（每一折都必须有增益才放行）
        self.groups = tuple(groups)
        self.clf_ = None
        self.selection_ = {}
        self.oof_ = None

    def fit(self, P0c, yc, P1c=None, Cc=None, sample_weight=None, groups=None) -> "GatedResidualHead":
        yc = np.asarray(yc, dtype=int)
        n = len(yc)
        self.n_classes_ = P0c.shape[1]
        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.oof_ = np.full((n, self.n_classes_), np.nan)
        if len(np.unique(yc)) < 2:
            return self
        folds = _folds(yc, self.k, self.seed, None if groups is None else np.asarray(groups))
        has = (True, P1c is not None, Cc is not None and np.asarray(Cc).shape[1] > 0)
        table, oof_store = {}, {}
        for g in self.groups:
            mask = GROUPS[g]
            if not all(h for h, m in zip(has, mask) if m):
                continue
            X = design(P0c, P1c, Cc, mask)
            for C in self.C_grid:
                oof = cross_fit(X, yc, sw, C, folds, self.n_classes_)
                fold_nll = np.array([weighted_nll(yc[va], oof[va], sw[va]) for _, va in folds])
                table[(g, C)] = {"mean_nll": float(fold_nll.mean()), "fold_nll": fold_nll}
                oof_store[(g, C)] = oof
        (g_star, C_star), _ = min(table.items(), key=lambda kv: kv[1]["mean_nll"])
        base = {C: table[("S0", C)] for C in self.C_grid if ("S0", C) in table}
        C_base = min(base, key=lambda C: base[C]["mean_nll"])
        chosen, reason = (g_star, C_star), "best_cv_nll"
        if self.rule != "none" and g_star != "S0":
            d = base[C_base]["fold_nll"] - table[(g_star, C_star)]["fold_nll"]
            se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.inf
            if self.rule == "consistency":
                reject = not bool((d > 0).all())
            else:
                reject = d.mean() <= {"1se": 1.0, "2se": 2.0}[self.rule] * se
            if reject:
                chosen, reason = ("S0", C_base), f"{self.rule}_fallback"
        self.selection_ = {
            "chosen_group": chosen[0], "chosen_C": chosen[1], "reason": reason,
            "best_group": g_star, "best_C": C_star,
            "cv_nll": {f"{g}|C={C}": round(v["mean_nll"], 4) for (g, C), v in table.items()},
            "cv_gain_vs_S0": round(base[C_base]["mean_nll"] - table[chosen]["mean_nll"], 4),
        }
        self.oof_ = oof_store[chosen]
        self.clf_ = _fit_lr(design(P0c, P1c, Cc, GROUPS[chosen[0]]), yc, sw, chosen[1], self.n_classes_)
        return self

    def predict_proba(self, P0, P1=None, C=None) -> np.ndarray:
        if self.clf_ is None:
            return np.asarray(P0, dtype=float).copy()
        return _predict_lr(self.clf_, design(P0, P1, C, GROUPS[self.selection_["chosen_group"]]))


class CostAwareCalibrator:
    """逐类对数权重 s：P_s ∝ P·exp(s)，最小化 Σ_i w_i·Σ_a softmin_a(risk_i)·C[y_i,a] + β·Brier + L2。
    真实标签 y_i 进入目标（否则可被"全部押安全类"平凡最小化）。"""

    def __init__(self, cost, beta: float = 0.25, l2: float = 0.1, temp: float = 0.5):
        self.cost = np.asarray(cost, dtype=float)
        self.beta, self.l2, self.temp = beta, l2, temp
        self.s_ = None

    def _proba(self, logP, s):
        z = logP + s[None, :]
        return np.exp(z - logsumexp(z, axis=1, keepdims=True))

    def fit(self, P, y, sample_weight=None) -> "CostAwareCalibrator":
        y = np.asarray(y, dtype=int)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        sw = sw / max(sw.sum(), EPS)
        logP = np.log(np.clip(P, EPS, 1.0))
        Y = np.zeros((len(y), P.shape[1]))
        Y[np.arange(len(y)), y] = 1.0
        W = self.cost[y]  # n x C_out：W[i, a] = C[y_i, a]

        def obj(s):
            p = self._proba(logP, s)
            risk = p @ self.cost
            a = -risk / self.temp
            a = a - a.max(axis=1, keepdims=True)
            w_act = np.exp(a)
            w_act = w_act / w_act.sum(axis=1, keepdims=True)
            cost_term = float(np.sum(sw * np.sum(w_act * W, axis=1)))
            brier = float(np.sum(sw * np.sum((p - Y) ** 2, axis=1)))
            return cost_term + self.beta * brier + 0.5 * self.l2 * float(np.sum(s ** 2))

        res = minimize(obj, np.zeros(P.shape[1]), method="L-BFGS-B", bounds=[(-3, 3)] * P.shape[1])
        self.s_ = res.x.astype(float)
        return self

    def predict_proba(self, P) -> np.ndarray:
        return self._proba(np.log(np.clip(P, EPS, 1.0)), self.s_)
