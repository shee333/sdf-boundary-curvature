"""沿法向的相关随机位移，用于 E3 的受控扰动实验。

位移场 η(s) 为周期平稳高斯过程，协方差
    C(r) = v² exp(−r² / (2ξ²))
即白噪声经高斯核平滑；在弧长域用周期卷积实现。
"""
from __future__ import annotations

import numpy as np

from .grid import Grid
from .shapes import points_in_polygon


def correlated_field(s: np.ndarray, rms: float, xi: float, rng: np.random.Generator) -> np.ndarray:
    """在等弧长采样点 s（闭合、均匀）上生成相关高斯位移。

    协方差严格取 C(r) = v² exp(−r² / (2ξ²))：对白噪声施加频域高斯滤波
    H(f) = exp(−π²ξ²f²)（f 为周/毫米），其功率谱 |H|² 的逆变换正是该协方差。
    滤波在频域完成，避免空间核截断与 FFT 回绕错位。
    """
    s = np.asarray(s, float)
    n = len(s)
    ds = float((s[-1] - s[0]) / (n - 1))
    w = rng.normal(size=n)
    f = np.fft.fftfreq(n, d=ds)
    H = np.exp(-np.pi**2 * xi**2 * f**2)
    eta = np.real(np.fft.ifft(np.fft.fft(w) * H))
    eta -= eta.mean()
    sd = eta.std()
    if sd > 0:
        eta *= rms / sd
    return eta


def displace_ring(points: np.ndarray, normals: np.ndarray, eta: np.ndarray) -> np.ndarray:
    return np.asarray(points, float) + normals * eta[:, None]


def rasterize_curve(points: np.ndarray, grid: Grid) -> np.ndarray:
    """顶点栅格化（matplotlib Path，像素中心判定）。"""
    from matplotlib.path import Path

    X, Y = grid.meshgrid()
    pts = np.column_stack([X.ravel(), Y.ravel()])
    m = Path(np.asarray(points, float), closed=True).contains_points(pts)
    return m.reshape(X.shape)


def perturb_mask(ring_points: np.ndarray, ring_normals: np.ndarray, grid: Grid,
                 rms: float, xi: float, rng: np.random.Generator, ds: float = 0.25):
    """按给定 RMS 与相关长度生成扰动掩膜，返回 (mask, eta_at_vertices, s)。"""
    from .shapes import resample_closed, outward_normals_ccw, arclength_and_tangent

    p = resample_closed(ring_points, ds)
    s, L, _ = arclength_and_tangent(p)
    s = np.arange(len(p)) * (L / len(p))
    nrm = outward_normals_ccw(p)
    eta = correlated_field(s, rms, xi, rng)
    q = displace_ring(p, nrm, eta)
    return rasterize_curve(q, grid), eta, s, p, nrm
