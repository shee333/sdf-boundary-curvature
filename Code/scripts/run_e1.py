#!/usr/bin/env python3
"""E1：相似分割下的频率实验。

固定振幅 A，改变空间波长 λ（由 m = round(L/λ) 给出），
在相同像素间距与网格相位下栅格化，比较：
  - 分割指标 Dice / HD95 / ASSD（应与 λ 基本无关）
  - 曲率 MAE（应随 (2π/λ)² 增长）

真值为扰动后的连续曲线（R0）。估计器为 M1（平滑 EDT）与 M0（原始差分）。
输出：runs/E1_<stamp>/cases.csv、manifest.json、summary.txt
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sdfgeo import Grid, experiment, shapes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "runs" / f"E1_{STAMP}"

FIXED_SIGMA_E1 = 1.5  # M6 在 E1 的冻结带宽（mm），项目决策值

SHAPES = {
    "circle20": lambda: shapes.Circle(20.0, center=(40.0, 40.0)),
    "ellipse30x18": lambda: shapes.Ellipse(30.0, 18.0, angle=0.0, center=(40.0, 40.0)),
    "flower4": lambda: shapes.Flower(20.0, 0.06, 4, center=(40.0, 40.0)),
}
AMPLITUDES = (0.25, 0.5, 1.0)
LAMBDAS = (32.0, 16.0, 8.0, 4.0)
SPACINGS = (0.5, 1.0, 1.5, 2.0)
PHASES = ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5))
PSI = (0.0, np.pi / 2)


def sigmas_for(h: float):
    lo = 0.75 * max(h, h)
    return [0.0] + [s for s in experiment.SIGMA_GRID if s >= lo]


def run_one(args):
    sname, A, lam, h, (px, py), psi = args
    clean = SHAPES[sname]()
    L = clean.perimeter()
    m = max(1, int(round(L / lam)))
    lam_eff = L / m
    grid = Grid(int(np.ceil(80.0 / h)), int(np.ceil(80.0 / h)), (h, h),
                origin=(px * h, py * h))
    clean_mask = clean.rasterize(grid)
    eta = shapes.integer_cycle_eta(A, m, phase=psi)
    case, aux = experiment.build_case(
        clean, eta, grid,
        sigmas=sigmas_for(h),
        case_id=f"{sname}|A{A}|lam{lam}|h{h}|p{px}_{py}|psi{psi:.2f}",
        meta={"shape": sname, "A": A, "lambda_target": lam, "lambda_eff": lam_eff,
              "m": m, "h": h, "phase_x": px, "phase_y": py, "psi": psi},
    )
    mm = experiment.mask_metrics(clean_mask, aux["mask"], grid)
    rows = []
    for j, sg in enumerate(case.sigma_mm):
        err, _ = experiment.evaluate_case(case, aux, j)
        rows.append(
            dict(
                case_id=case.case_id, shape=sname, A=A, lambda_target=lam,
                lambda_eff=lam_eff, m=m, h=h, phase_x=px, phase_y=py, psi=psi,
                sigma=float(sg), **err, **mm,
                perimeter_obs=case.meta["perimeter_obs"],
                perimeter_true=case.meta["perimeter_true"],
                rms_disp=case.meta["rms_disp"],
                slope=float(2 * np.pi * case.meta["max_disp"] / lam_eff),
                issues=";".join(case.meta["issues"]),
            )
        )
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = [s for s in SHAPES] and [
        (s, A, lam, h, ph, psi)
        for s in SHAPES
        for A in AMPLITUDES
        for lam in LAMBDAS
        for h in SPACINGS
        for ph in PHASES
        for psi in PSI
    ]
    print(f"configs: {len(cfg)}", flush=True)
    from multiprocessing import Pool

    t0 = time.time()
    allrows = []
    with Pool(processes=3) as pool:
        for k, rows in enumerate(pool.imap_unordered(run_one, cfg, chunksize=4), 1):
            allrows.extend(rows)
            if k % 25 == 0:
                print(f"[{k}/{len(cfg)}] {time.time()-t0:.0f}s", flush=True)
    import pandas as pd

    df = pd.DataFrame(allrows)
    df.to_parquet(OUT / "cases.parquet")
    df.to_csv(OUT / "cases.csv", index=False)
    manifest = {
        "experiment": "E1",
        "stamp": STAMP,
        "n_configs": len(cfg),
        "fixed_sigma_mm": FIXED_SIGMA_E1,
        "shapes": list(SHAPES),
        "amplitudes_mm": list(AMPLITUDES),
        "lambda_target_mm": list(LAMBDAS),
        "spacings_mm": list(SPACINGS),
        "phases": PHASES,
        "psi": [float(p) for p in PSI],
        "sigma_grid": list(experiment.SIGMA_GRID),
        "reference": "R0 (continuous perturbed curve)",
        "estimator": "M1 smoothed EDT; M0 raw central differences at sigma=0",
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"done in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
