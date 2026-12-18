#!/usr/bin/env python3
"""连续带宽估计：去掉七档候选带宽的量化。

对每位患者，用单调三次插值（PCHIP）在 log σ–log SD 上拟合，求解
1.96·SD(σ) = ε 的最小正根，得到连续的 σ_stab。同时给出离散网格上的结果，
用于说明量化误差的大小。

输入：
  --synthetic  scalemap 运行目录（anchors.parquet）
  --observers  observers 运行目录（observers.csv）

输出：runs/continuous_<stamp>/summary.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / f"continuous_{time.strftime('%Y%m%d_%H%M%S')}"
SIGMAS = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0])
EPS = (0.005, 0.01, 0.02, 0.04)
Z = 1.959964


def continuous(sd_by_patient: pd.DataFrame, sigmas=SIGMAS):
    """sd_by_patient: index=patient, columns=sigma -> median SD."""
    rows = []
    for pid, r in sd_by_patient.iterrows():
        sd = r.values.astype(float)
        ok = np.isfinite(sd) & (sd > 0)
        if ok.sum() < 3:
            continue
        f = PchipInterpolator(np.log(sigmas[ok]), np.log(sd[ok]), extrapolate=False)
        grid = np.exp(np.linspace(np.log(sigmas[ok][0]), np.log(sigmas[ok][-1]), 400))
        val = np.exp(f(np.log(grid)))
        for eps in EPS:
            m = Z * val <= eps
            rows.append(dict(patient=pid, eps=eps,
                             sigma=float(grid[np.argmax(m)]) if m.any() else np.inf))
    return pd.DataFrame(rows)


def discrete(sd_by_patient: pd.DataFrame, sigmas=SIGMAS):
    rows = []
    cols = {}
    for sg in sigmas:
        for c in sd_by_patient.columns:
            if np.isclose(float(c), sg):
                cols[sg] = c
    for pid, r in sd_by_patient.iterrows():
        for eps in EPS:
            hit = np.inf
            for sg in sigmas:
                v = r[cols[sg]] if sg in cols else np.nan
                if np.isfinite(v) and Z * v <= eps:
                    hit = sg
                    break
            rows.append(dict(patient=pid, eps=eps, sigma=hit))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", required=True)
    ap.add_argument("--observers", required=True)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    allrows, details = [], []
    for tag, sd in [
        ("synthetic", synthetic_sd(Path(a.synthetic))),
        ("observers", observer_sd(Path(a.observers))),
    ]:
        for method, df in [("continuous", continuous(sd)), ("discrete", discrete(sd))]:
            df = df.assign(source=tag, method=method)
            details.append(df)
            for eps, g in df.groupby("eps"):
                v = g.sigma.replace(np.inf, np.nan).dropna()
                allrows.append(dict(source=tag, method=method, eps=eps,
                                    n=len(v), median=float(v.median()),
                                    q25=float(v.quantile(.25)), q75=float(v.quantile(.75)),
                                    unreported=float((g.sigma == np.inf).mean())))
    out = pd.DataFrame(allrows)
    out.to_csv(OUT / "summary.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(OUT / "detail.csv", index=False)
    print(out.round(3).to_string(index=False))
    (OUT / "manifest.json").write_text(json.dumps(
        {"synthetic": a.synthetic, "observers": a.observers,
         "definition": "PCHIP on log sigma vs log SD; solve 1.96 SD = eps"},
        indent=1), encoding="utf-8")
    print("->", OUT)


def synthetic_sd(run: Path):
    a = pd.read_parquet(run / "anchors.parquet")
    rows = {}
    for pid, g in a.groupby("patient"):
        rows[pid] = {sg: g[f"sd_{sg:g}"].median() for sg in SIGMAS}
    return pd.DataFrame.from_dict(rows, orient="index")


def observer_sd(run: Path):
    df = pd.read_csv(run / "observers.csv").set_index("patient")
    return pd.DataFrame({sg: df[f"sd_{sg:g}"] for sg in SIGMAS})


if __name__ == "__main__":
    main()
