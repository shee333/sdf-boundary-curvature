#!/usr/bin/env python3
"""谱模型的分步核验：从生成器到栅格，偏差出现在哪一步。

背景：稿件式 5 的前因子写成 ξ2/ξ1，对应"功率谱幅值固定"的假设；而
`perturbation.correlated_field` 把每次实现归一化到同一均方根 v，对应的
协方差是 C(r)=v²exp(−r²/2ξ²)，其功率谱幅值正比于 v²ξ，因此标准差之比
的前因子应为 sqrt(ξ2/ξ1)。本脚本用三条路径核对：

  (1) 连续模型   R(σ)=sqrt(ξ2/ξ1)[(σ²+ξ1²/2)/(σ²+ξ2²/2)]^{5/4}
  (2) 连续模拟   在圆上直接生成位移、解析求曲率、沿弧长高斯平滑，不栅格化
  (3) 栅格管线   与 E1/谱迁移实验相同的 EDT + 高斯导数 + 锚点映射

若 (2) 与 (1) 一致而 (3) 偏离，则偏差来自栅格化；若 (2) 已偏离，则生成器
的离散构造（截断核、归一化、闭合周期）是原因。

输出：runs/spectrum_theory_<stamp>/summary.csv、eta_stats.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import Grid, evaluate, geometry, perturbation, shapes, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / f"spectrum_theory_{time.strftime('%Y%m%d_%H%M%S')}"

R = 20.0
XI = (1.5, 6.0)
SIGMAS = (1.0, 2.0, 4.0, 6.0)
RMS = 0.35
N = 2048           # 弧长采样点数，ds ≈ 0.061 mm
N_REP = 200


def model(sigma, xi1, xi2):
    sigma = np.asarray(sigma, float)
    return np.sqrt(xi2 / xi1) * ((sigma**2 + xi1**2 / 2) / (sigma**2 + xi2**2 / 2)) ** 1.25


def gauss_smooth_periodic(x, sigma, ds):
    """频域高斯平滑，避免空间核在 FFT 中的回绕错位。"""
    n = len(x)
    f = np.fft.fftfreq(n, d=ds)
    H = np.exp(-2 * np.pi**2 * sigma**2 * f**2)
    return np.real(np.fft.ifft(np.fft.fft(x) * H))


def continuous_run():
    ds = 2 * np.pi * R / N
    s = np.arange(N) * ds
    kappa = {}
    stats = []
    for xi in XI:
        rng = np.random.default_rng(int(xi * 1000) + 7)
        reps = np.empty((N_REP, N))
        etas = []
        for k in range(N_REP):
            eta = perturbation.correlated_field(s, RMS, xi, rng)
            etas.append(eta)
            r = R + eta
            # 极坐标曲率（θ 均匀，r(θ) 精确）
            kth = 2 * np.pi * np.fft.fftfreq(N, d=1 / N)   # 每采样点的角频率
            r1 = np.fft.ifft(1j * kth * np.fft.fft(r)).real / R
            r2 = np.fft.ifft(-(kth**2) * np.fft.fft(r)).real / R**2
            reps[k] = (r**2 + 2 * r1**2 - r * r2) / (r**2 + r1**2) ** 1.5
        etas = np.array(etas)
        # 生成器的经验相关长度（按 C(r)/C(0)=1/e 定义）
        c = np.mean([np.correlate(e - e.mean(), e - e.mean(), "full")[N - 1:] for e in etas[:40]], axis=0)
        c /= c[0]
        idx = np.argmax(c < np.exp(-1))
        stats.append(dict(xi=xi, rms_emp=float(etas.std()), xi_emp=float(idx * ds),
                          eta_min=float(etas.min()), eta_max=float(etas.max())))
        for sg in SIGMAS:
            sm = np.array([gauss_smooth_periodic(x, sg, ds) for x in reps])
            kappa[(xi, sg)] = sm.std(axis=0).mean()
    rows = []
    for sg in SIGMAS:
        rows.append(dict(path="continuous_sim", sigma=sg,
                         ratio=kappa[(6.0, sg)] / kappa[(1.5, sg)],
                         model=float(model(sg, *XI))))
    return rows, stats


def pipeline_run(h=0.5, n_rep=36):
    """与谱迁移实验相同的栅格管线，圆 R=20。"""
    circle = shapes.Circle(R, center=(40.0, 40.0))
    n = int(np.ceil(80.0 / h))
    grid = Grid(n, n, (h, h))
    mask = circle.rasterize(grid)
    ring = sdf.main_ring(sdf.extract_rings(mask, grid))
    pts, nrm, _ = sdf.anchors(ring, 0.5)
    out = {}
    for xi in XI:
        rng = np.random.default_rng(int(h * 10000) * 17 + int(xi * 10))
        reps = np.full((n_rep, len(pts), len(SIGMAS)), np.nan)
        for k in range(n_rep):
            mp, _, _, _, _ = perturbation.perturb_mask(ring.points, ring.normal, grid, RMS, xi, rng)
            Fp = sdf.signed_edt(mp, grid)
            rp = sdf.main_ring(sdf.extract_rings(mp, grid))
            pp, nn, sp = sdf.anchors(rp, 0.5)
            for j, sg in enumerate(SIGMAS):
                b = geometry.estimate_curve(Fp, grid, pp, nn, sg)
                mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp, {"k": b["kappa"]}, b["valid"])
                reps[k, :, j] = mapp["k"]
        for j, sg in enumerate(SIGMAS):
            out[(xi, sg)] = np.nanstd(reps[:, :, j], axis=0).mean()
    return [dict(path=f"raster_h{h}", sigma=sg, ratio=out[(6.0, sg)] / out[(1.5, sg)]
                 , model=float(model(sg, *XI))) for sg in SIGMAS]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, stats = continuous_run()
    print(pd.DataFrame(stats).to_string(index=False), flush=True)
    rows += pipeline_run()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "eta_stats.csv", index=False)
    print(df.pivot(index="sigma", columns="path", values="ratio").round(3).to_string(), flush=True)
    print("model:", [round(float(model(s, *XI)), 3) for s in SIGMAS])
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "spectrum_theory", "R_mm": R, "xi": list(XI), "rms_mm": RMS,
         "sigmas": list(SIGMAS), "n_rep_continuous": N_REP, "n_points": N,
         "n_rep_raster": 36, "note": "fixed-RMS generator; sqrt(xi2/xi1) prefactor"},
        indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
