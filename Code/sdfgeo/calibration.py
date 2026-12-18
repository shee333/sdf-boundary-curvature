"""患者级共形校准：非一致性分数、有限样本分位数、预测带。

概率事件（方案第 14 节）：
- S_max = max_k e_ik / u_ik，覆盖整组离散锚点；
- S_95  = 第 95 百分位 e_ik / u_ik（经验分布，不插值），覆盖 ≥95% 锚点。
分位数取 k* = ceil((n+1)(1-α))，k*>n 时返回 +inf（不可用），
不把无限宽解释为成功。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np


def case_score(errors: np.ndarray, scales: np.ndarray, kind: str = "max") -> float:
    """单个病例的非一致性分数。无效点（nan）按无穷处理。"""
    e = np.asarray(errors, float)
    u = np.asarray(scales, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = e / np.maximum(u, 1e-12)
    r = np.where(np.isfinite(r), r, np.inf)
    if len(r) == 0:
        return np.inf
    if np.any(~np.isfinite(r)):
        return np.inf
    if kind == "max":
        return float(np.max(r))
    if kind == "p95":
        return empirical_quantile(r, 0.95)
    raise ValueError(f"unknown score kind {kind}")


def empirical_quantile(x: np.ndarray, level: float) -> float:
    """满足经验累积比例 ≥ level 的最小观测值（禁止线性插值）。"""
    v = np.sort(np.asarray(x, float))
    if len(v) == 0:
        return np.inf
    idx = int(math.ceil(level * len(v))) - 1
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[idx])


def conformal_quantile(scores: np.ndarray, alpha: float) -> tuple[float, int, int]:
    """返回 (q, k*, n)。k* > n 时 q = +inf。"""
    v = np.sort(np.asarray(scores, float))
    n = len(v)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf"), k, n
    return float(v[k - 1]), k, n


@dataclass
class CalibrationRecord:
    kind: str
    alpha: float
    n: int
    k: int
    q: float
    score_definition: str
    unit: str = "dimensionless"
    reference: str = "R0"
    notes: str = ""


def calibrate(scores: np.ndarray, alpha: float, kind: str, reference: str = "R0") -> CalibrationRecord:
    q, k, n = conformal_quantile(scores, alpha)
    return CalibrationRecord(
        kind=kind,
        alpha=alpha,
        n=n,
        k=k,
        q=q,
        score_definition="max_k e_ik/u_ik" if kind == "max" else "Q_0.95,k(e_ik/u_ik)",
        reference=reference,
    )


def prediction_band(kappa: np.ndarray, u: np.ndarray, q: float):
    lo = kappa - q * u
    hi = kappa + q * u
    covered = np.isfinite(lo) & np.isfinite(hi)
    return lo, hi, covered


def coverage(errors: np.ndarray, u: np.ndarray, q: float, kind: str = "max"):
    """按预定义覆盖事件计算是否命中。"""
    e = np.abs(np.asarray(errors, float))
    u = np.asarray(u, float)
    ok = np.isfinite(e) & np.isfinite(u)
    if not ok.all():
        return False, 0.0
    r = e / np.maximum(u, 1e-12)
    if kind == "max":
        return bool(np.max(r) <= q), float(np.max(r))
    if kind == "p95":
        return bool(empirical_quantile(r, 0.95) <= q), empirical_quantile(r, 0.95)
    raise ValueError(kind)
