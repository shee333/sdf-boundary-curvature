"""单例运行器：从解析形状到扰动掩膜、估计与评价。

一个 case 的完整链条：
    清洁形状 → 法向扰动曲线（连续真值）→ 栅格化掩膜 → 有符号距离场
    → 观测轮廓与锚点 → 各带宽 σ 下的投影与曲率 → 与真值配对评价
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import evaluate, geometry, sdf, shapes
from .grid import Grid

SIGMA_GRID = (0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


@dataclass
class CaseResult:
    case_id: str
    meta: dict
    sigma_mm: np.ndarray
    kappa: np.ndarray  # (n_sigma, n_anchor)
    valid: np.ndarray
    reason: np.ndarray
    ref_kappa: np.ndarray  # (n_anchor,) 真值
    ref_s: np.ndarray
    est_s: np.ndarray
    paired: dict | None = None
    metrics: dict = field(default_factory=dict)


def build_case(
    clean: shapes.Shape,
    eta: Callable,
    grid: Grid,
    sigmas=SIGMA_GRID,
    anchor_ds: float = 0.5,
    clean_mask: np.ndarray | None = None,
    case_id: str = "case",
    meta: dict | None = None,
):
    """构造扰动并逐带宽估计。返回 CaseResult（尚未与真值配对）。"""
    pert = shapes.PerturbedCurve(clean, eta, n=16384)
    mask = pert.rasterize(grid)
    issues = sdf.check_mask(mask, grid)
    F = sdf.signed_edt(mask, grid)
    rings = sdf.extract_rings(mask, grid)
    ring = sdf.main_ring(rings)
    pts, nrm, s_est = sdf.anchors(ring, anchor_ds)

    # 真值：在参考曲线上按等弧长取锚点（独立于观测轮廓）
    ref_curve = pert.dense_curve()
    k_ref_curve = pert.true_curvature()
    rs, rL = evaluate.arclength(ref_curve)
    n_ref = max(16, int(round(rL / anchor_ds)))
    s_ref = np.arange(n_ref) * (rL / n_ref)
    order = np.argsort(rs)
    k_ref = np.interp(s_ref, rs[order], k_ref_curve[order])
    # 只用来定位：把参考锚点放在参考曲线上
    ref_pts = np.column_stack(
        [
            np.interp(s_ref, rs[order], ref_curve[order, 0]),
            np.interp(s_ref, rs[order], ref_curve[order, 1]),
        ]
    )

    K = np.full((len(sigmas), len(pts)), np.nan)
    V = np.zeros((len(sigmas), len(pts)), bool)
    R = np.empty((len(sigmas), len(pts)), dtype=object)
    for j, sg in enumerate(sigmas):
        res = geometry.estimate_curve(F, grid, pts, nrm, sg)
        K[j] = res["kappa"]
        V[j] = res["valid"]
        R[j] = res["reason"]

    meta = dict(meta or {})
    meta.update(
        {
            "issues": issues,
            "perimeter_obs": ring.perimeter(),
            "perimeter_true": float(pert.L),
            "rms_disp": pert.rms_displacement,
            "max_disp": pert.max_displacement,
            "lambda_mm": meta.get("lambda_mm", np.nan),
            "slope": 2 * np.pi * pert.max_displacement / meta.get("lambda_mm", np.inf)
            if meta.get("lambda_mm")
            else np.nan,
        }
    )
    return CaseResult(
        case_id=case_id,
        meta=meta,
        sigma_mm=np.asarray(sigmas, float),
        kappa=K,
        valid=V,
        reason=R,
        ref_kappa=k_ref,
        ref_s=s_ref,
        est_s=s_est,
    ), dict(ref_pts=ref_pts, ref_curve=ref_curve, pert=pert, mask=mask, grid=grid, ring=ring)


def evaluate_case(case: CaseResult, aux: dict, sigma_index: int | None = None, kappa_override=None):
    """把参考锚点映射到观测轮廓并计算配对误差。"""
    ref_pts = aux["ref_pts"]
    est_pts = aux["ring"].points
    est_s = case.est_s
    if kappa_override is not None:
        k_pred = kappa_override
        valid = np.isfinite(k_pred)
    else:
        j = sigma_index if sigma_index is not None else 0
        k_pred = case.kappa[j]
        valid = case.valid[j]
    out, audit = evaluate.map_to_estimate(
        ref_pts, est_pts, est_s, {"kappa": k_pred}, valid
    )
    err = evaluate.paired_errors(out["kappa"], case.ref_kappa, out["valid"])
    err["offset_max"] = audit["offset_max"]
    return err, out


def mask_metrics(mask_a, mask_b, grid):
    return {
        "dice": evaluate.dice(mask_a, mask_b),
        "hd95": evaluate.hd95(mask_a, mask_b, grid),
        "assd": evaluate.assd(mask_a, mask_b, grid),
    }
