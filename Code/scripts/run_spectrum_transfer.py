#!/usr/bin/env python3
"""误差谱的迁移实验：相关长度改变时，测量标准差如何随带宽变化。

对同一批真实掩膜，分别以 ξ=1.5 mm 与 ξ=6 mm 的相关法向扰动各生成 12 份副本，
逐带宽估计锚点标准差 SD_ξ(σ)。

局部谱模型（方案 F09，高频近似）给出
    SD(σ; ξ) ∝ sqrt( ξ · (σ² + ξ²/2)^(-5/2) )
因此两个相关长度之间的比值有**可证伪的**预测：
    SD(σ;ξ₂)/SD(σ;ξ₁) = (ξ₂/ξ₁) · [(σ²+ξ₁²/2)/(σ²+ξ₂²/2)]^(5/4)
该比值随 σ 单调增大，在某个 σ 处穿过 1。

本实验回答两个问题：
  Q1 实测比值是否服从上述曲线（谱模型是否可迁移）；
  Q2 用 ξ=1.5 的副本选出的带宽，在 ξ=6 的误差下是否仍满足同一容差（可靠性预测是否成立）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import evaluate, geometry, io_cmr, perturbation, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "runs" / f"spectrum_{STAMP}"

SIGMAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
XI_PAIR = (1.5, 6.0)
N_REP = 12
RMS_INNER = 0.35
N_PATIENTS = 40


def ratio_model(sigma, xi1, xi2):
    sigma = np.asarray(sigma, float)
    return np.sqrt(xi2 / xi1) * ((sigma**2 + xi1**2 / 2) / (sigma**2 + xi2**2 / 2)) ** 1.25


def run_one(pdir: Path):
    name = pdir.name
    try:
        _, mask, grid, qc = io_cmr.load_acdc(pdir, "ED")
    except Exception:  # noqa: BLE001
        return []
    main = sdf.main_ring(sdf.extract_rings(mask, grid))
    F = sdf.signed_edt(mask, grid)
    pts, nrm, _ = sdf.anchors(main, 0.5)
    N, J = len(pts), len(SIGMAS)
    rows = []
    for xi in XI_PAIR:
        rng = np.random.default_rng(int(name[7:]) * 31 + int(xi * 10))
        reps = np.full((N_REP, N, J), np.nan)
        for k in range(N_REP):
            mp, _, _, _, _ = perturbation.perturb_mask(main.points, main.normal, grid,
                                                       RMS_INNER, xi, rng)
            Fp = sdf.signed_edt(mp, grid)
            rp = sdf.main_ring(sdf.extract_rings(mp, grid))
            pp, nn, sp = sdf.anchors(rp, 0.5)
            for j, sg in enumerate(SIGMAS):
                b = geometry.estimate_curve(Fp, grid, pp, nn, sg)
                mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp, {"k": b["kappa"]}, b["valid"])
                reps[k, :, j] = mapp["k"]
        sd = np.nanstd(reps, axis=0)
        for i in range(0, N, 4):  # 每 4 个锚点存一个，控制体积
            for j, sg in enumerate(SIGMAS):
                if np.isfinite(sd[i, j]):
                    rows.append(dict(patient=name, xi=xi, anchor=i, sigma=sg, sd=float(sd[i, j])))
    return rows


def main():
    import pandas as pd
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))[:N_PATIENTS]
    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, dirs, chunksize=1), 1):
            rows.extend(r)
            if k % 10 == 0:
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "sd.parquet")
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "spectrum_transfer", "stamp": STAMP, "xi_pair": list(XI_PAIR),
         "n_rep": N_REP, "rms_mm": RMS_INNER, "sigmas": list(SIGMAS),
         "n_patients": len(dirs), "reference": "R1"}, indent=1), encoding="utf-8")

    piv = df.groupby(["sigma", "xi"]).sd.median().unstack()
    piv["ratio"] = piv[XI_PAIR[1]] / piv[XI_PAIR[0]]
    piv["model"] = ratio_model(piv.index.values, *XI_PAIR)
    print("\n== median SD by sigma and correlation length ==")
    print(piv.round(4).to_string())
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
