#!/usr/bin/env python3
"""E1 双真值：同一批观测分别对照扰动后曲线与原曲线。

第二轮评审指出，E1 把扰动后的连续曲线 Γη 当作真值，而"扰动"在分割误差
语境下应当被消除。本脚本保留原分析，并加算第二行：

  重建误差  MAE(κ_est, κ_Γη)  细节能否被重建
  解剖偏离  MAE(κ_est, κ_Γ0)  把 η 视为分割误差时相对原解剖的总误差
  敏感性    MAE(κ_est, κ_Γ0) 与 MAE(κ_est, κ_Γη) 的差

Γ0 的曲率由解析形状给出：把参考锚点投影到 Γ0 上取最近点，再按该点弧长
在解析曲率表中插值。两行使用同一批有效锚点。

输出：runs/E1two_<stamp>/cases.parquet、summary.txt
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import Grid, evaluate, experiment, shapes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "runs" / f"E1two_{STAMP}"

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


def clean_curvature(clean, P):
    """P 投影到原曲线的稠密折线，取最近点的解析曲率。"""
    from scipy.spatial import cKDTree
    P = np.asarray(P, float)
    q = clean.dense_curve(16384)
    k = clean.true_curvature(len(q))
    _, idx = cKDTree(q).query(P)
    return k[idx]


def run_one(args):
    sname, A, lam, h, (px, py), psi = args
    clean = SHAPES[sname]()
    L = clean.perimeter()
    m = max(1, int(round(L / lam)))
    lam_eff = L / m
    grid = Grid(int(np.ceil(80.0 / h)), int(np.ceil(80.0 / h)), (h, h),
                origin=(px * h, py * h))
    eta = shapes.integer_cycle_eta(A, m, phase=psi)
    case, aux = experiment.build_case(
        clean, eta, grid, sigmas=sigmas_for(h),
        case_id=f"{sname}|A{A}|lam{lam}|h{h}|p{px}_{py}|psi{psi:.2f}",
        meta={"shape": sname, "A": A, "lambda_target": lam, "lambda_eff": lam_eff,
              "m": m, "h": h, "phase_x": px, "phase_y": py, "psi": psi})

    ref_pts = np.asarray(aux["ref_pts"], float)
    k0 = clean_curvature(clean, ref_pts)

    rows = []
    for j, sg in enumerate(case.sigma_mm):
        _, out = experiment.evaluate_case(case, aux, j)
        ok = out["valid"] & np.isfinite(out["kappa"]) & np.isfinite(case.ref_kappa) & np.isfinite(k0)
        e_eta = out["kappa"][ok] - case.ref_kappa[ok]
        e_0 = out["kappa"][ok] - k0[ok]
        rows.append(dict(
            case_id=case.case_id, shape=sname, A=A, lambda_target=lam,
            lambda_eff=lam_eff, m=m, h=h, phase_x=px, phase_y=py, psi=psi,
            sigma=float(sg), n_common=int(ok.sum()),
            mae_eta=float(np.mean(np.abs(e_eta))),
            mae0=float(np.mean(np.abs(e_0))),
            bias_eta=float(np.mean(e_eta)),
            bias0=float(np.mean(e_0)),
            mae0_p90=float(np.percentile(np.abs(e_0), 90)),
            slope=float(2 * np.pi * case.meta["max_disp"] / lam_eff),
        ))
    return rows


def main():
    import pandas as pd
    from multiprocessing import Pool

    os.makedirs(OUT, exist_ok=True)
    cfg = [(s, A, lam, h, ph, psi)
           for s in SHAPES for A in AMPLITUDES for lam in LAMBDAS
           for h in SPACINGS for ph in PHASES for psi in PSI]
    print(f"configs: {len(cfg)}", flush=True)
    t0 = time.time()
    rows = []
    with Pool(processes=3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, cfg, chunksize=4), 1):
            rows.extend(r)
            if k % 100 == 0:
                print(f"[{k}/{len(cfg)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "cases.parquet")
    df.to_csv(OUT / "cases.csv", index=False)

    # 固定带宽 1.5 mm 的汇总：按波长与形状
    sub = df[np.isclose(df.sigma, 1.5)]
    lines = ["sigma=1.5 mm, 共同有效锚点", ""]
    for lam in LAMBDAS:
        g = sub[sub.lambda_target == lam]
        lines.append(f"lambda={lam:>4.0f}: MAE_eta {g.mae_eta.median():.4f}  "
                     f"MAE0 {g.mae0.median():.4f}  ratio {g.mae0.median()/g.mae_eta.median():.2f}")
    lines.append("")
    for s in SHAPES:
        g = sub[sub["shape"] == s]
        lines.append(f"{s:<12s}: MAE_eta {g.mae_eta.median():.4f}  "
                     f"MAE0 {g.mae0.median():.4f}")
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "E1-two-truths", "n_configs": len(cfg),
         "definitions": {"mae_eta": "vs perturbed analytic curve",
                         "mae0": "vs original analytic curve, nearest-point projection"},
         "sigmas": list(experiment.SIGMA_GRID)}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
