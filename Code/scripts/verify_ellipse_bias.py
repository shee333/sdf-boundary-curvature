#!/usr/bin/env python3
"""E0 独立连续核验：高斯平滑零水平线上的曲率偏差（方案第 06、08 节表 1）。

对象：半轴 a=30 mm、b=18 mm 的椭圆，长轴端点 (30,0)。
做法：在 (30,0) 邻域取均匀求积网格，逐节点求椭圆的精确最近点距离 d，
      用各向同性高斯核的解析导数直接卷积得到 F、Fx、Fyy，
      再以牛顿迭代求 y=0 上的零点 x*，取 κ = Fyy/Fx。
真值 κ0 = a/b² = 0.0925926 mm⁻¹；理论展开：
      仅 κ³:      κ0 + σ²κ0³/2
      含 κ_ss:    κ0 + σ²(κ_ss+κ³)/2,  κ_ss/κ³ = −3(1−b²/a²) = −1.92
不做栅格掩膜、不用患者数据、不引用原稿预实验结果。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo.shapes import Ellipse  # noqa: E402

A, B = 30.0, 18.0
K0 = A / B**2
RATIO = -3.0 * (1.0 - B**2 / A**2)


def field_and_derivatives(h: float, half_width: float = 10.0):
    xs = np.arange(A - half_width, A + half_width + 0.5 * h, h)
    ys = np.arange(-half_width, half_width + 0.5 * h, h)
    X, Y = np.meshgrid(xs, ys)
    P = np.column_stack([X.ravel(), Y.ravel()])
    ell = Ellipse(A, B)
    d, _ = ell.nearest_distance(P, iters=120)
    # 内部取负（内负外正），否则卷积对象是 |d| 而非有符号距离
    inside = ell.inside(P[:, 0], P[:, 1])
    d = np.where(inside, -d, d)
    d = d.reshape(X.shape)
    return xs, ys, d


def convolve_curvature(xs, ys, d, sigma, h):
    s = sigma / h
    F = ndi.gaussian_filter(d, (s, s), truncate=6.0, mode="nearest")
    Fx = ndi.gaussian_filter(d, (s, s), order=(0, 1), truncate=6.0, mode="nearest") / h
    Fyy = ndi.gaussian_filter(d, (s, s), order=(2, 0), truncate=6.0, mode="nearest") / h**2

    def val(arr, x, y):
        j = (x - xs[0]) / h
        i = (y - ys[0]) / h
        return ndi.map_coordinates(arr, [[i], [j]], order=3, mode="nearest")[0]

    x = A
    for _ in range(20):
        f = val(F, x, 0.0)
        g = val(Fx, x, 0.0)
        if abs(g) < 1e-12:
            break
        step = f / g
        x -= step
        if abs(step) < 1e-7:
            break
    return {
        "x_zero": float(x),
        "drift_mm": float(x - A),
        "Fx": float(val(Fx, x, 0.0)),
        "Fyy": float(val(Fyy, x, 0.0)),
        "kappa": float(val(Fyy, x, 0.0) / val(Fx, x, 0.0)),
    }


def main():
    rows = []
    for sigma in (0.25, 0.5, 1.0):
        res = {}
        for h in (0.05, 0.025):
            xs, ys, d = field_and_derivatives(h)
            res[h] = convolve_curvature(xs, ys, d, sigma, h)
        conv = res[0.025]["kappa"]
        k3 = K0 + 0.5 * sigma**2 * K0**3
        kfull = K0 + 0.5 * sigma**2 * (RATIO * K0**3 + K0**3)
        rows.append(
            {
                "sigma_mm": sigma,
                "kappa0": K0,
                "only_kappa3": k3,
                "with_kss": kfull,
                "convolved": conv,
                "convergence_h0.05_vs_0.025": abs(res[0.05]["kappa"] - conv),
                "drift_mm": res[0.025]["drift_mm"],
                "sign_of_bias": "negative" if conv < K0 else "positive",
            }
        )
        print(
            f"σ={sigma:4.2f} mm | κ³={k3:.6f} | κ_ss+κ³={kfull:.6f} | "
            f"卷积={conv:.6f} | Δh={abs(res[0.05]['kappa']-conv):.1e} | "
            f"零线内移 {res[0.025]['drift_mm']*1e3:+.1f} µm"
        )
    print(f"κ0={K0:.6f} mm^-1, κ_ss/κ³={RATIO:.3f}")
    out = Path(__file__).resolve().parents[1] / "runs" / "E0_ellipse_bias.json"
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
