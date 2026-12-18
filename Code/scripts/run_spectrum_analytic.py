#!/usr/bin/env python3
"""解析圆的谱迁移对照：同一流程在无解剖复杂性的圆上重复。

论文 3.6 节引用了一组解析圆结果（间距 1.5625 mm 与 0.5 mm 下的标准差比值），
先前未留下输出文件。本脚本按相同设置重跑并存档。

圆 R=20 mm；ξ∈{1.5,6} mm；均方根 0.35 mm；每档 12 份副本；
带宽 σ∈{1,2,4,6} mm；比值取 SD(ξ=6)/SD(ξ=1.5)。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import Grid, evaluate, geometry, perturbation, sdf, shapes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / f"spectrum_analytic_{time.strftime('%Y%m%d_%H%M%S')}"

SIGMAS = (1.0, 2.0, 4.0, 6.0)
XI = (1.5, 6.0)
N_REP = 36
RMS = 0.35
SPACINGS = (0.5, 1.5625)


def ratio_model(sigma, xi1, xi2):
    sigma = np.asarray(sigma, float)
    return np.sqrt(xi2 / xi1) * ((sigma**2 + xi1**2 / 2) / (sigma**2 + xi2**2 / 2)) ** 1.25


def run_spacing(h: float):
    circle = shapes.Circle(20.0, center=(40.0, 40.0))
    n = int(np.ceil(80.0 / h))
    grid = Grid(n, n, (h, h))
    mask = circle.rasterize(grid)
    ring = sdf.main_ring(sdf.extract_rings(mask, grid))
    F = sdf.signed_edt(mask, grid)
    pts, nrm, _ = sdf.anchors(ring, 0.5)
    rows = []
    for xi in XI:
        rng = np.random.default_rng(int(h * 10000) * 17 + int(xi * 10))
        reps = np.full((N_REP, len(pts), len(SIGMAS)), np.nan)
        for k in range(N_REP):
            mp, _, _, _, _ = perturbation.perturb_mask(ring.points, ring.normal, grid,
                                                       RMS, xi, rng)
            Fp = sdf.signed_edt(mp, grid)
            rp = sdf.main_ring(sdf.extract_rings(mp, grid))
            pp, nn, sp = sdf.anchors(rp, 0.5)
            for j, sg in enumerate(SIGMAS):
                b = geometry.estimate_curve(Fp, grid, pp, nn, sg)
                mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp,
                                                   {"k": b["kappa"]}, b["valid"])
                reps[k, :, j] = mapp["k"]
        sd = np.nanstd(reps, axis=0)
        for j, sg in enumerate(SIGMAS):
            rows.append(dict(h=h, xi=xi, sigma=sg, sd=float(np.nanmedian(sd[:, j]))))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for h in SPACINGS:
        t0 = time.time()
        rows.extend(run_spacing(h))
        print(f"h={h} done {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sd.csv", index=False)
    piv = df.pivot_table(index=["h", "sigma"], columns="xi", values="sd").reset_index()
    piv["ratio"] = piv[6.0] / piv[1.5]
    piv["model"] = ratio_model(piv.sigma.values, *XI)
    print(piv.round(3).to_string(index=False))
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "spectrum_analytic", "sigmas": list(SIGMAS), "xi": list(XI),
         "n_rep": N_REP, "rms_mm": RMS, "spacings_mm": list(SPACINGS),
         "reference": "R0 continuous circle"}, indent=1), encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
