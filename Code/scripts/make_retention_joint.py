#!/usr/bin/env python3
"""每位患者在其自身稳定带宽处的结构保留率。

输入：
  --continuous  continuous_<stamp>（含 detail.csv）
  --retention   retention_<stamp>（含 patients.csv）

对每位患者，取 ε=0.01 mm^-1 的连续稳定带宽 σ_stab，在 log σ–log 幅度
（及 log σ–峰数）上用 PCHIP 插值到该带宽，再除以 σ=1.5 mm 时的值。

输出：runs/retention_joint_<stamp>/{points.csv, summary.txt}
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
SIG = np.array([1.5, 2.0, 3.0, 4.0, 6.0, 8.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--continuous", required=True)
    ap.add_argument("--retention", required=True)
    a = ap.parse_args()
    out = ROOT / "runs" / f"retention_joint_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)

    cont = pd.read_csv(Path(a.continuous) / "detail.csv")
    syn = cont[(cont.source == "synthetic") & (cont.method == "continuous") &
               (cont.eps == 0.01)].set_index("patient").sigma
    ret = pd.read_csv(Path(a.retention) / "patients.csv").set_index("patient")

    rows = []
    for pid in ret.index:
        s = syn.get(pid, np.nan)
        if not np.isfinite(s) or s > SIG[-1]:
            continue
        amp = ret.loc[pid, [f"amp_{x:g}" for x in SIG]].values.astype(float)
        peak = ret.loc[pid, [f"peaks_{x:g}" for x in SIG]].values.astype(float)
        ra = np.exp(PchipInterpolator(np.log(SIG), np.log(amp))(np.log(s))) / amp[0]
        rp = PchipInterpolator(np.log(SIG), peak)(np.log(s)) / max(peak[0], 1)
        rows.append(dict(patient=pid, sigma=float(s), amp_ret=float(ra), peak_ret=float(rp)))
    d = pd.DataFrame(rows)
    d.to_csv(out / "points.csv", index=False)
    txt = (f"n = {len(d)}\n"
           f"sigma_stab median {d.sigma.median():.3f} mm, IQR "
           f"{d.sigma.quantile(.25):.3f}-{d.sigma.quantile(.75):.3f}\n"
           f"amplitude retention median {d.amp_ret.median():.4f}, IQR "
           f"{d.amp_ret.quantile(.25):.4f}-{d.amp_ret.quantile(.75):.4f}\n"
           f"peak retention median {d.peak_ret.median():.4f}, IQR "
           f"{d.peak_ret.quantile(.25):.4f}-{d.peak_ret.quantile(.75):.4f}\n")
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt, end="")
    print("->", out)


if __name__ == "__main__":
    main()
