#!/usr/bin/env python3
"""结构保留率：增大带宽在压低波动的同时抹掉了多少形态。

最低稳定带宽只约束方差，不约束偏差与结构保留。本脚本在 100 例未扰动的
ACDC 掩膜上，逐带宽计算沿轮廓的曲率幅度与局部峰数，并相对于 1.5 mm
（多数病例可用的最细带宽）归一：

  amplitude(σ) = p95(κ) − p5(κ)          沿轮廓的稳健幅度
  retention(σ) = amplitude(σ) / amplitude(1.5)
  peak_retention(σ) = 峰数(σ) / 峰数(1.5)  find_peaks，prominence ≥ 0.01 mm⁻¹

另给出理论一维高斯保留率 exp(−σ²ω²/2)，ω=2π/λ，供对照。

输出：runs/retention_<stamp>/summary.csv、patients.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import geometry, io_cmr, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"retention_{time.strftime('%Y%m%d_%H%M%S')}"

SIGMAS = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
PROM = 0.01


def run_one(pdir: Path):
    name = pdir.name
    try:
        _, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    except Exception:  # noqa: BLE001
        return None
    ring = sdf.main_ring(sdf.extract_rings(mask, grid))
    F = sdf.signed_edt(mask, grid)
    pts, nrm, s = sdf.anchors(ring, 0.5)
    row = dict(patient=name)
    for sg in SIGMAS:
        b = geometry.estimate_curve(F, grid, pts, nrm, sg)
        k = np.where(b["valid"], b["kappa"], np.nan)
        amp = np.nanpercentile(k, 95) - np.nanpercentile(k, 5)
        ok = np.isfinite(k)
        pk, _ = find_peaks(np.where(ok, k, 0.0), prominence=PROM)
        row[f"amp_{sg:g}"] = float(amp)
        row[f"peaks_{sg:g}"] = int(len(pk))
    return row


def main():
    import multiprocessing as mp

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))
    t0 = time.time()
    rows = []
    with mp.Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, dirs, chunksize=1), 1):
            if r:
                rows.append(r)
            if k % 20 == 0:
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values("patient")
    df.to_csv(OUT / "patients.csv", index=False)

    summ = []
    for sg in SIGMAS:
        a = df[f"amp_{sg:g}"].values
        p = df[f"peaks_{sg:g}"].values
        summ.append(dict(
            sigma=sg,
            amp_median=float(np.median(a)),
            retention_median=float(np.median(a / df["amp_1.5"].values)),
            retention_q25=float(np.percentile(a / df["amp_1.5"].values, 25)),
            retention_q75=float(np.percentile(a / df["amp_1.5"].values, 75)),
            peaks_median=float(np.median(p)),
            peak_retention=float(np.median(p / np.maximum(df["peaks_1.5"].values, 1))),
        ))
    sd = pd.DataFrame(summ)
    sd.to_csv(OUT / "summary.csv", index=False)
    print(sd.round(3).to_string(index=False))
    th = []
    for lam in (16.0, 32.0):
        th.append({f"theory_retention_lam{lam:g}": {sg: float(np.exp(-0.5 * sg**2 * (2 * np.pi / lam) ** 2)) for sg in SIGMAS}})
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "retention", "sigmas": list(SIGMAS), "prominence": PROM,
         "definition": "amplitude = p95-p5 of kappa along contour; retention vs sigma=1.5",
         "theory": th, "n_patients": len(df)}, indent=1), encoding="utf-8")
    print("theory:", json.dumps(th, indent=1))
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
