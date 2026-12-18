"""平滑场的一、二阶导数，零水平线投影与曲率估计。

全部运算在物理单位下进行：导数核按像素间距换算为 mm⁻¹、mm⁻²。
曲率使用完整公式（方案 F03），不假定平滑场仍满足 |∇F| = 1。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .grid import Grid


def curvature_from_derivatives(Fx, Fy, Fxx, Fxy, Fyy):
    """κ = (Fx²Fyy − 2FxFyFxy + Fy²Fxx) / (Fx²+Fy²)^{3/2}。

    内负外正的精确距离场给出凸外圈 κ>0。
    """
    g2 = Fx**2 + Fy**2
    num = Fx**2 * Fyy - 2.0 * Fx * Fy * Fxy + Fy**2 * Fxx
    with np.errstate(divide="ignore", invalid="ignore"):
        k = num / np.power(g2, 1.5)
    k = np.where(g2 < 1e-12, np.nan, k)
    return k


@dataclass
class DerivativeField:
    sigma: float
    F: np.ndarray
    Fx: np.ndarray
    Fy: np.ndarray
    Fxx: np.ndarray
    Fxy: np.ndarray
    Fyy: np.ndarray

    def grad_mag(self):
        return np.hypot(self.Fx, self.Fy)

    def kappa(self):
        return curvature_from_derivatives(self.Fx, self.Fy, self.Fxx, self.Fxy, self.Fyy)


def derivative_field(F: np.ndarray, grid: Grid, sigma: float, truncate: float = 6.0) -> DerivativeField:
    """对 F 做各向异性高斯平滑并给出导数场（物理单位）。"""
    sy = sigma / grid.hy
    sx = sigma / grid.hx
    kw = dict(truncate=truncate, mode="nearest")

    def g(order):
        return ndi.gaussian_filter(F, sigma=(sy, sx), order=order, **kw)

    F0 = g((0, 0))
    Fx = g((0, 1)) / grid.hx
    Fy = g((1, 0)) / grid.hy
    Fxx = g((0, 2)) / grid.hx**2
    Fyy = g((2, 0)) / grid.hy**2
    Fxy = g((1, 1)) / (grid.hx * grid.hy)
    return DerivativeField(sigma, F0, Fx, Fy, Fxx, Fxy, Fyy)


def raw_derivative_field(F: np.ndarray, grid: Grid) -> DerivativeField:
    """不做平滑，直接中心差分（M0 基线）。"""
    Fx = np.gradient(F, grid.hx, axis=1)
    Fy = np.gradient(F, grid.hy, axis=0)
    Fxx = np.gradient(Fx, grid.hx, axis=1)
    Fyy = np.gradient(Fy, grid.hy, axis=0)
    Fxy = np.gradient(Fx, grid.hy, axis=0)
    return DerivativeField(0.0, F, Fx, Fy, Fxx, Fxy, Fyy)


def sample_arrays(arrays: np.ndarray | list[np.ndarray], grid: Grid, X, Y, order: int = 1):
    """双线性/三次插值采样场；X、Y 为物理坐标。支持标量输入。"""
    scalar = np.isscalar(X) or np.ndim(X) == 0
    Xa = np.atleast_1d(np.asarray(X, float))
    Ya = np.atleast_1d(np.asarray(Y, float))
    i = (Ya - grid.origin[1]) / grid.hy
    j = (Xa - grid.origin[0]) / grid.hx
    if isinstance(arrays, list):
        out = [ndi.map_coordinates(a, [i, j], order=order, mode="nearest") for a in arrays]
        return [o[0] for o in out] if scalar else out
    v = ndi.map_coordinates(arrays, [i, j], order=order, mode="nearest")
    return float(v[0]) if scalar else v


@dataclass
class ProjectionConfig:
    t_max_mm: float = 3.0
    step_mm: float = 0.1  # 采样步长上限
    grad_min: float = 0.1
    bisect_tol_mm: float = 0.001
    multi_root_policy: str = "invalid"  # 'invalid' | 'nearest'
    min_root_sep_mm: float = 0.5


def _bisect(F, grid, p, n, lo, hi, tol):
    """在 p + t n 上二分零点，返回 t。"""
    fa = float(sample_arrays(F, grid, *(p + lo * n)))
    for _ in range(60):
        if hi - lo <= tol:
            break
        mid = 0.5 * (lo + hi)
        fm = float(sample_arrays(F, grid, *(p + mid * n)))
        if fm == 0.0:
            return mid
        if fa * fm <= 0:
            hi = mid
        else:
            lo, fa = mid, fm
    return 0.5 * (lo + hi)


def project_to_zero_crossing(
    df: DerivativeField,
    grid: Grid,
    points: np.ndarray,
    normals: np.ndarray,
    cfg: ProjectionConfig = ProjectionConfig(),
):
    """从锚点沿法线寻找平滑场零点。

    返回 dict：t（偏移 mm）、valid、reason（首个失败原因）、n_roots。
    多根、无根、梯度过小、越界均标记无效并给出 reason。
    """
    n_pts = len(points)
    t_out = np.full(n_pts, np.nan)
    valid = np.zeros(n_pts, dtype=bool)
    reason = np.full(n_pts, "", dtype=object)
    n_roots = np.zeros(n_pts, dtype=int)

    step = min(cfg.step_mm, 0.25 * min(grid.hx, grid.hy))
    ts = np.arange(-cfg.t_max_mm, cfg.t_max_mm + 1e-9, max(step, 0.02))
    F = df.F
    for k in range(n_pts):
        p, n = points[k], normals[k]
        X = p[0] + ts * n[0]
        Y = p[1] + ts * n[1]
        vals = sample_arrays(F, grid, X, Y)
        sign = np.sign(vals)
        idx = np.where(sign[:-1] * sign[1:] < 0)[0]
        if len(idx) == 0:
            reason[k] = "no_root"
            continue
        roots = []
        for q in idx:
            lo, hi = ts[q], ts[q + 1]
            roots.append(_bisect(F, grid, p, n, lo, hi, cfg.bisect_tol_mm))
        roots = np.array(sorted(roots, key=lambda v: abs(v)))
        # 合并相距小于 min_root_sep 的重复根
        merged = [roots[0]]
        for r in roots[1:]:
            if abs(r - merged[-1]) > cfg.min_root_sep_mm:
                merged.append(r)
        n_roots[k] = len(merged)
        if len(merged) > 1 and cfg.multi_root_policy == "invalid":
            reason[k] = f"multi_root:{len(merged)}"
            t_out[k] = merged[0]
            continue
        t = merged[0]
        # 梯度检查
        Xr, Yr = p + t * n
        gx, gy = sample_arrays([df.Fx, df.Fy], grid, np.array([Xr]), np.array([Yr]))
        gmag = float(np.hypot(gx[0], gy[0]))
        if not np.isfinite(gmag) or gmag < cfg.grad_min:
            reason[k] = "weak_gradient"
            t_out[k] = t
            continue
        t_out[k] = t
        valid[k] = True
    return {"t": t_out, "valid": valid, "reason": reason, "n_roots": n_roots}


def curvature_at_projection(
    df: DerivativeField, grid: Grid, points, normals, t_off, valid, reason, n_roots
):
    """在投影零点处插值导数并计算曲率。"""
    q = points + t_off[:, None] * normals
    X = q[:, 0]
    Y = q[:, 1]
    ok = np.isfinite(X) & np.isfinite(Y)
    kappa = np.full(len(points), np.nan)
    if ok.any():
        Fx, Fy, Fxx, Fxy, Fyy = sample_arrays(
            [df.Fx, df.Fy, df.Fxx, df.Fxy, df.Fyy], grid, X[ok], Y[ok]
        )
        kappa[ok] = curvature_from_derivatives(Fx, Fy, Fxx, Fxy, Fyy)
    valid = valid & np.isfinite(kappa)
    reason = np.array(reason, dtype=object)
    reason[~valid & (reason == "")] = "bad_kappa"
    return {
        "points": q,
        "kappa": kappa,
        "valid": valid,
        "reason": reason,
        "t": t_off,
        "n_roots": n_roots,
    }


def estimate_curve(
    F: np.ndarray,
    grid: Grid,
    anchors_pts: np.ndarray,
    anchors_nrm: np.ndarray,
    sigma: float,
    cfg: ProjectionConfig = ProjectionConfig(),
    df: DerivativeField | None = None,
):
    """单一带宽 σ 下的完整估计：投影 + 曲率。"""
    if df is None:
        df = raw_derivative_field(F, grid) if sigma <= 0 else derivative_field(F, grid, sigma)
    pr = project_to_zero_crossing(df, grid, anchors_pts, anchors_nrm, cfg)
    return curvature_at_projection(
        df, grid, anchors_pts, anchors_nrm, pr["t"], pr["valid"], pr["reason"], pr["n_roots"]
    )
