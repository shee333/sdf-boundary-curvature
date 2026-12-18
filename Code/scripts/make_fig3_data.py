#!/usr/bin/env python3
"""从 E3 存档重建图 3 的三张数据表。

图 3 需要 (a,b) 逐例汇总、(c,d) 一个代表性病例的成对曲率剖面。
旧表的剖面来自一次未存档的交互运行；本脚本按 E3 的同一流程重算，
使图与 run 目录逐项对应。

用法：python3 make_fig3_data.py <E3 run 目录>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import evaluate, geometry, io_cmr, perturbation, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
BUNDLE = ROOT.parent / "figures" / "fig-real-mask-instability" / "code"
RMS, XI = 0.5, 3.0
SIGMAS = (1.5, 4.0)


def example(name="patient001"):
    pdir = DATA / name
    _, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    main = sdf.main_ring(sdf.extract_rings(mask, grid))
    F = sdf.signed_edt(mask, grid)
    pts, nrm, _ = sdf.anchors(main, 0.5)
    rng = np.random.default_rng(int(name[7:]) + 20261216)
    mp, *_ = perturbation.perturb_mask(main.points, main.normal, grid, RMS, XI, rng)
    Fp = sdf.signed_edt(mp, grid)
    ring_p = sdf.main_ring(sdf.extract_rings(mp, grid))
    pts_p, nrm_p, s_p = sdf.anchors(ring_p, 0.5)
    rows = []
    for sg in SIGMAS:
        a = geometry.estimate_curve(F, grid, pts, nrm, sg)
        b = geometry.estimate_curve(Fp, grid, pts_p, nrm_p, sg)
        mapp, _ = evaluate.map_to_estimate(pts, ring_p.points, s_p, {"k": b["kappa"]}, b["valid"])
        s = np.arange(len(pts)) / len(pts)
        for i in range(len(pts)):
            rows.append(dict(s_norm=s[i], sigma=sg, M=a["kappa"][i], Mp=mapp["k"][i],
                             valid=bool(a["valid"][i] and mapp["valid"][i])))
    pd.DataFrame(rows).to_csv(BUNDLE / "e3_example.csv", index=False)


def main(run: str):
    df = pd.read_csv(Path(run) / "cases.csv")
    df = df[df.ok == True]  # noqa: E712
    g15 = df[np.isclose(df.sigma, 1.5)].dropna(subset=["dk_median_abs"])
    med = g15.dk_median_abs.median()
    name = g15.iloc[(g15.dk_median_abs - med).abs().argmin()].patient
    df.to_csv(BUNDLE / "e3_cases.csv", index=False)
    rows = []
    for sg, g in df[df.sigma >= 1.5].groupby("sigma"):
        rows.append(dict(sigma=sg, dk=g.dk_median_abs.median(),
                         p90=g.dk_p90_abs.median(), kmabs=g.kappa_median_abs.median(),
                         valid=g.valid_frac.mean(),
                         ratio=g.dk_median_abs.median() / g.kappa_median_abs.median()
                         if g.kappa_median_abs.median() else np.nan))
    pd.DataFrame(rows).to_csv(BUNDLE / "e3_sigma.csv", index=False)
    example(name)
    print("example patient", name, "| median dk", round(float(med), 4), "->", BUNDLE)


if __name__ == "__main__":
    main(sys.argv[1])
