#!/usr/bin/env python3
"""从尺度图与谱迁移存档重建图 4 的四张数据表。

  eps_curve.csv      逐患者、逐容差的 sigma_stab
  sd_patients.csv    逐患者、逐带宽的中位标准差
  septal_lateral.csv 逐患者在 sigma=2 mm 的室间隔/游离壁标准差
  spectrum_ratio.csv 三个来源的 SD 比值（真实掩膜、解析圆两种间距）

用法：python3 make_fig4_data.py <scalemap 目录> <spectrum 目录> <analytic 目录>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT.parent / "figures" / "fig-measurement-floor" / "code"
SIGMAS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]


def eps_curve(patients: pd.DataFrame):
    rows = []
    for _, r in patients.iterrows():
        for eps in (0.005, 0.01, 0.02, 0.04):
            v = r[f"sigma_min_eps{eps:g}"]
            if np.isfinite(v):
                rows.append(dict(eps=eps, sigma_min=float(v)))
    pd.DataFrame(rows).to_csv(BUNDLE / "eps_curve.csv", index=False)


def sd_patients(anchors: pd.DataFrame):
    rows = []
    for pid, g in anchors.groupby("patient"):
        r = {"patient": pid}
        for sg in SIGMAS:
            r[f"{sg:g}"] = float(g[f"sd_{sg:g}"].median())
        rows.append(r)
    pd.DataFrame(rows).to_csv(BUNDLE / "sd_patients.csv", index=False)


def septal_lateral(anchors: pd.DataFrame, sg=2.0):
    rows = []
    for pid, g in anchors.groupby("patient"):
        a = g.loc[g.septal, f"sd_{sg:g}"]
        b = g.loc[~g.septal, f"sd_{sg:g}"]
        if len(a) and len(b) and np.isfinite(a.median()) and np.isfinite(b.median()):
            rows.append(dict(patient=pid, lateral=float(b.median()), septal=float(a.median())))
    pd.DataFrame(rows).to_csv(BUNDLE / "septal_lateral.csv", index=False)


def spectrum(scalemap_sd: Path, analytic_sd: Path):
    s = pd.read_parquet(scalemap_sd)
    p = s.groupby(["sigma", "xi"]).sd.median().unstack()
    p["ratio"] = p[6.0] / p[1.5]
    rows = [dict(sigma=sg, ratio=float(r["ratio"]), h=1.5625, source="LV masks")
            for sg, r in p.iterrows()]
    a = pd.read_csv(analytic_sd)
    piv = a.pivot_table(index=["h", "sigma"], columns="xi", values="sd").reset_index()
    piv["ratio"] = piv[6.0] / piv[1.5]
    for _, r in piv.iterrows():
        rows.append(dict(sigma=float(r["sigma"]), ratio=float(r["ratio"]),
                         h=float(r["h"]), source="analytic circle"))
    pd.DataFrame(rows).to_csv(BUNDLE / "spectrum_ratio.csv", index=False)


def main(mapdir: str, specdir: str, anadir: str):
    patients = pd.read_csv(Path(mapdir) / "patients.csv")
    anchors = pd.read_parquet(Path(mapdir) / "anchors.parquet")
    eps_curve(patients)
    sd_patients(anchors)
    septal_lateral(anchors)
    spectrum(Path(specdir) / "sd.parquet", Path(anadir) / "sd.csv")
    print("updated", BUNDLE)


if __name__ == "__main__":
    main(*sys.argv[1:4])
