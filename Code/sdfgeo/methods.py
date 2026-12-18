"""多方法曲率估计基线 M0–M5，供横向对比实验使用。

统一约定：所有方法输出位于轮廓等弧长锚点（anchor_ds）上的有符号曲率，
内负外正——凸外圈 κ>0，与 `geometry.curvature_from_derivatives` 一致。

方法定义与尺度参数（各方法的参数名义上不可直接等同，跨方法比较须沿完整
误差/保留曲线或匹配稳定性条件）：
  M0  未平滑 SDF + 中心差分          param 忽略（等价 sigma=0）
  M1  高斯平滑 SDF + 归一化梯度散度   param = 高斯带宽 σ (mm)
  M2  轮廓高斯平滑 + 周期三次 B 样条  param = 轮廓弧长方向高斯带宽 σ (mm)
  M3  局部二次多项式（切向坐标）      param = 高斯权重带宽 σ (mm)
  M4  二维积分不变量（圆盘面积）      param = 圆盘半径 r (mm)
  M5  局部圆拟合（Pratt 代数拟合）     param = 局部半窗宽 w (mm)

M2–M5 在轮廓的等弧长重采样（ds=0.25 mm）上计算，再插值到锚点；M0/M1 直接
在 SDF 场上投影计算（与原 E1/E3 管线完全一致）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import interpolate, ndimage as ndi

from . import evaluate, geometry, sdf, shapes
from .grid import Grid

DS_RESAMPLE = 0.25  # mm，M2–M5 的轮廓离散
DEFAULT_SIGMAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


# ---------------------------------------------------------------- contour prep
@dataclass
class ContourWork:
    ring: sdf.Ring
    anchors_pts: np.ndarray
    anchors_nrm: np.ndarray
    anchors_s: np.ndarray
    q: np.ndarray  # 等弧长重采样点 (ds = DS_RESAMPLE)
    s_anchor_idx: np.ndarray
    ds: float


def prepare_contour(ring: sdf.Ring, anchor_ds: float = 0.5) -> ContourWork:
    """把环整理为 M2–M5 所需形式；锚点与 `sdf.anchors` 规则完全一致。"""
    pts, nrm, a_s = sdf.anchors(ring, anchor_ds)
    q = shapes.resample_closed(ring.points, DS_RESAMPLE)
    seg = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    L = float(seg.sum())
    n = len(q)
    ds = L / n
    # anchors() 从同一首点出发按等弧长取点，直接按弧长比例索引
    idx = np.round(a_s / ds).astype(int) % n
    return ContourWork(ring, pts, nrm, a_s, q, idx, ds)


# ---------------------------------------------------------------- helpers
def _spectral_kappa(p: np.ndarray):
    """对等弧长闭合折线做周期谱微分求曲率（CCW 为正）。"""
    n = len(p)
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    L = float(seg.sum())
    ds = L / n
    f = np.fft.fftfreq(n, d=ds)
    w = 2 * np.pi * f
    x = np.fft.fft(p[:, 0])
    y = np.fft.fft(p[:, 1])
    dx = np.fft.ifft(1j * w * x).real
    dy = np.fft.ifft(1j * w * y).real
    ddx = np.fft.ifft(-(w**2) * x).real
    ddy = np.fft.ifft(-(w**2) * y).real
    return (dx * ddy - dy * ddx) / np.power(dx**2 + dy**2, 1.5)


def _orient_kappa(kappa: np.ndarray, ring: sdf.Ring) -> np.ndarray:
    """保证符号约定：凸外圈 κ>0（与主轮廓面积方向一致）。

    `extract_rings` 保证前景在左（外法线指向背景），因此外圈为 CCW，谱微分
    给出正曲率；对孔洞（CW）也自洽。此处仅做数值方向兜底。
    """
    return kappa


def _gaussian_smooth_contour(q: np.ndarray, sigma_mm: float) -> np.ndarray:
    """沿弧长的周期高斯平滑（频域实现，等价于周期卷积）。"""
    n = len(q)
    seg = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    ds = float(seg.sum()) / n
    f = np.fft.fftfreq(n, d=ds)
    H = np.exp(-2 * np.pi**2 * sigma_mm**2 * f**2)
    x = np.fft.ifft(np.fft.fft(q[:, 0]) * H).real
    y = np.fft.ifft(np.fft.fft(q[:, 1]) * H).real
    return np.column_stack([x, y])


# ---------------------------------------------------------------- M2
def _cubic_bspline(t):
    a = np.abs(t)
    out = np.zeros_like(t, dtype=float)
    m1 = a <= 1
    out[m1] = 2 / 3 - a[m1] ** 2 + a[m1] ** 3 / 2
    m2 = (a > 1) & (a < 2)
    out[m2] = (2 - a[m2]) ** 3 / 6
    return out


def _cubic_bspline_d(t):
    a = np.abs(t)
    s = np.sign(t)
    out = np.zeros_like(t, dtype=float)
    m1 = a <= 1
    out[m1] = s[m1] * (-2 * a[m1] + 1.5 * a[m1] ** 2)
    m2 = (a > 1) & (a < 2)
    out[m2] = s[m2] * (-0.5 * (2 - a[m2]) ** 2)
    return out


def _cubic_bspline_dd(t):
    a = np.abs(t)
    out = np.zeros_like(t, dtype=float)
    m1 = a <= 1
    out[m1] = -2 + 3 * a[m1]
    m2 = (a > 1) & (a < 2)
    out[m2] = 2 - a[m2]
    return out


def _periodic_bspline_curves(q: np.ndarray, knot_mm: float, der: int = 0):
    """周期三次 B 样条最小二乘拟合等弧长闭合轮廓，返回导数（物理单位）。

    基函数为中心化三次 B 样条，节点间距 knot_mm（即该方法的尺度参数）。
    """
    n = len(q)
    seg = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    L = float(seg.sum())
    s = np.concatenate([[0.0], np.cumsum(seg)])[:-1]
    M = max(8, int(round(L / knot_mm)))
    knot = L / M
    t = s / knot
    j = np.arange(M)[None, :]
    T = t[:, None] - j  # (n, M)
    T = np.where(T > M / 2, T - M, T)
    T = np.where(T < -M / 2, T + M, T)
    fx = {0: _cubic_bspline, 1: _cubic_bspline_d, 2: _cubic_bspline_dd}[der]
    B0 = _cubic_bspline(T)
    A = B0.T @ B0 + 1e-9 * np.eye(M)
    cx = np.linalg.solve(A, B0.T @ q[:, 0])
    cy = np.linalg.solve(A, B0.T @ q[:, 1])
    if der == 0:
        return B0 @ cx, B0 @ cy
    B = fx(T)
    fac = 1.0 / knot**der
    return (B @ cx) * fac, (B @ cy) * fac


def m2_kappa(q: np.ndarray, knot_mm: float) -> np.ndarray:
    """M2：周期三次 B 样条最小二乘拟合轮廓并解析求曲率。

    尺度参数 knot_mm 为节点间距（mm）：越大越平滑，等价于带宽。
    """
    dx, dy = _periodic_bspline_curves(q, knot_mm, der=1)
    ddx, ddy = _periodic_bspline_curves(q, knot_mm, der=2)
    return (dx * ddy - dy * ddx) / np.power(dx**2 + dy**2, 1.5)


# ---------------------------------------------------------------- M3
def m3_kappa(q: np.ndarray, sigma_mm: float, chunk: int = 512) -> np.ndarray:
    """M3：切向坐标系下的局部二次多项式拟合（高斯核权重）。

    v(u) = a + b u + c u²，κ = −2c/(1+b²)^{3/2}（v 沿外法线，凸时 c<0）。
    窗口取 |u| ≤ 4σ（Gaussian 权重在此处已 < 1e-3）。
    """
    n = len(q)
    seg = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    ds = float(seg.sum()) / n
    half = max(4, int(np.ceil(4.0 * sigma_mm / ds)))
    half = min(half, n // 2 - 1)
    idx = np.arange(-half, half + 1)
    out = np.full(n, np.nan)
    # 切向
    t = np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nt = np.column_stack([t[:, 1], -t[:, 0]])  # 外法线
    for start in range(0, n, chunk):
        ids = np.arange(start, min(start + chunk, n))
        j = (ids[:, None] + idx[None, :]) % n  # (m, k)
        d = q[j] - q[ids][:, None, :]
        u = np.einsum("mki,mi->mk", d, t[ids])
        v = np.einsum("mki,mi->mk", d, nt[ids])
        w = np.exp(-0.5 * (u / max(sigma_mm, 1e-9)) ** 2)
        A0 = w.sum(1)
        A1 = (w * u).sum(1)
        A2 = (w * u**2).sum(1)
        A3 = (w * u**3).sum(1)
        A4 = (w * u**4).sum(1)
        b0 = (w * v).sum(1)
        b1 = (w * u * v).sum(1)
        b2 = (w * u**2 * v).sum(1)
        M = np.empty((len(ids), 3, 3))
        M[:, 0, 0], M[:, 0, 1], M[:, 0, 2] = A0, A1, A2
        M[:, 1, 0], M[:, 1, 1], M[:, 1, 2] = A1, A2, A3
        M[:, 2, 0], M[:, 2, 1], M[:, 2, 2] = A2, A3, A4
        rhs = np.stack([b0, b1, b2], axis=1)
        det = np.linalg.det(M)
        ok = np.abs(det) > 1e-12
        coef = np.full((len(ids), 3), np.nan)
        coef[ok] = np.linalg.solve(M[ok], rhs[ok][:, :, None])[:, :, 0]
        b, cc = coef[:, 1], coef[:, 2]
        out[ids] = -2.0 * cc / np.power(1.0 + b**2, 1.5)
    return out


# ---------------------------------------------------------------- M4
def m4_kappa(q: np.ndarray, r_mm: float) -> np.ndarray:
    """M4：二维面积积分不变量，κ = 3(πr²/2 − A(r))/r³。

    以轮廓多边形构造 shapely 面，在每个点的圆盘内求与区域相交的精确面积。
    对凸外圈 κ>0。
    """
    from shapely.geometry import Point, Polygon
    from shapely.prepared import prep

    poly = Polygon(q)
    if not poly.is_valid:
        poly = poly.buffer(0)
    P = prep(poly)
    n = len(q)
    out = np.full(n, np.nan)
    for i in range(n):
        disk = Point(float(q[i, 0]), float(q[i, 1])).buffer(r_mm, quad_segs=32)
        try:
            a = P.context.intersection(disk).area
        except Exception:  # noqa: BLE001
            continue
        out[i] = 3.0 * (0.5 * np.pi * r_mm**2 - a) / r_mm**3
    return out


# ---------------------------------------------------------------- M5
def m5_kappa(q: np.ndarray, half_mm: float) -> np.ndarray:
    """M5：局部圆拟合（Pratt 代数拟合），半窗宽 half_mm，窗口为 ±half_mm。

    拟合圆的圆心相对锚点法向的内外决定符号：圆心位于内法线一侧为正曲率。
    """
    import circle_fit as cf

    n = len(q)
    seg = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    ds = float(seg.sum()) / n
    half = max(2, int(np.round(half_mm / ds)))
    half = min(half, n // 2 - 1)
    idx = np.arange(-half, half + 1)
    out = np.full(n, np.nan)
    t = np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nt = np.column_stack([t[:, 1], -t[:, 0]])  # 外法线
    for i in range(n):
        j = (i + idx) % n
        P = q[j]
        with np.errstate(all="ignore"):
            try:
                amp = cf.prattSVD(P)[:3]
                xc, yc, r = float(np.real(amp[0])), float(np.real(amp[1])), float(np.real(amp[2]))
            except Exception:  # noqa: BLE001
                continue
        if not np.all(np.isfinite([xc, yc, r])) or r <= 0:
            continue
        # 圆心在内法线一侧（与 -nt 同向）→ 凸 → 正
        sgn = 1.0 if ((np.array([xc, yc]) - q[i]) @ (-nt[i])) > 0 else -1.0
        out[i] = sgn / r
    return out


# ---------------------------------------------------------------- dispatch
METHODS = ("M0", "M1", "M2", "M3", "M4", "M5")
METHOD_NAMES = {
    "M0": "未平滑 SDF（中心差分）",
    "M1": "高斯平滑 SDF（散度）",
    "M2": "轮廓高斯平滑 + 周期 B 样条",
    "M3": "局部二次多项式",
    "M4": "面积积分不变量",
    "M5": "局部圆拟合（Pratt）",
}


def estimate_mask(
    mask: np.ndarray,
    grid: Grid,
    method: str,
    param: float,
    anchor_ds: float = 0.5,
    prepared: dict | None = None,
):
    """对单个掩膜运行指定方法，返回锚点上的估计与诊断。

    prepared: 可选预计算 {F, work} 以加速同掩膜多参数扫描。
    返回 dict：points, nrm, s, kappa, valid, reason, anchor_ds, info
    """
    if prepared is None:
        prepared = {}
    if "work" not in prepared:
        rings = sdf.extract_rings(mask, grid)
        ring = sdf.main_ring(rings)
        prepared["work"] = prepare_contour(ring, anchor_ds)
    w: ContourWork = prepared["work"]

    if method in ("M0", "M1"):
        if "F" not in prepared:
            prepared["F"] = sdf.signed_edt(mask, grid)
        F = prepared["F"]
        sigma = 0.0 if method == "M0" else float(param)
        r = geometry.estimate_curve(F, grid, w.anchors_pts, w.anchors_nrm, sigma)
        return dict(points=w.anchors_pts, nrm=w.anchors_nrm, s=w.anchors_s,
                    kappa=r["kappa"], valid=r["valid"], reason=r["reason"],
                    anchor_ds=anchor_ds, info={})

    q = w.q
    if method == "M2":
        kq = m2_kappa(q, float(param))
    elif method == "M3":
        kq = m3_kappa(q, float(param))
    elif method == "M4":
        kq = m4_kappa(q, float(param))
    elif method == "M5":
        kq = m5_kappa(q, float(param))
    else:
        raise ValueError(method)

    k = kq[w.s_anchor_idx].copy()
    valid = np.isfinite(k)
    reason = np.where(valid, "", "nan")
    return dict(points=w.anchors_pts, nrm=w.anchors_nrm, s=w.anchors_s,
                kappa=k, valid=valid, reason=reason, anchor_ds=anchor_ds, info={})


def method_cost(mask: np.ndarray, grid: Grid, method: str, param: float) -> float:
    """测单掩膜单参数的墙钟耗时（秒，取两次中位数）。"""
    import time

    prep = {}
    ts = []
    for _ in range(2):
        t0 = time.perf_counter()
        estimate_mask(mask, grid, method, param, prepared=prep)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))
