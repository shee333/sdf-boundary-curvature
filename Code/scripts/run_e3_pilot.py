#!/usr/bin/env python3
"""E3 先导：ACDC 真实掩膜的受控扰动稳定性。

每位患者一个 ED 中段掩膜 M，施加一个冻结的相关法向扰动（RMS 0.5 mm，ξ=3 mm）
得到 M'，在同一批原始锚点上比较 κ̂(M') 与 κ̂(M)。

证据层级：R1（同一真实掩膜经锁定流程的原始测量）。不涉及解剖真值。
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
OUT = ROOT / "runs" / f"E3pilot_{STAMP}"

SIGMA_GRID = (0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
RMS, XI = 0.5, 3.0


def run_one(pdir: Path):
    name = pdir.name
    try:
        img, mask, grid, qc = io_cmr.load_acdc(pdir, "ED")
    except Exception as e:  # noqa: BLE001
        return [{"patient": name, "ok": False, "error": f"{type(e).__name__}: {e}"}]

    h = max(grid.hx, grid.hy)
    sigmas = [s for s in SIGMA_GRID if s >= 0.75 * h] + [0.0]
    rings = sdf.extract_rings(mask, grid)
    main = sdf.main_ring(rings)
    F = sdf.signed_edt(mask, grid)
    pts, nrm, s_anchor = sdf.anchors(main, 0.5)

    rng = np.random.default_rng(abs(hash(name)) % (2**32) if False else int(name[7:]) + 20261216)
    mp, _, _, _, _ = perturbation.perturb_mask(main.points, main.normal, grid, RMS, XI, rng)
    Fp = sdf.signed_edt(mp, grid)
    ring_p = sdf.main_ring(sdf.extract_rings(mp, grid))
    pts_p, nrm_p, s_p = sdf.anchors(ring_p, 0.5)

    dice = evaluate.dice(mask, mp)
    hd95 = evaluate.hd95(mask, mp, grid)
    rows = []
    kappa_stability = {}
    for sg in sigmas:
        a = geometry.estimate_curve(F, grid, pts, nrm, sg)
        b = geometry.estimate_curve(Fp, grid, pts_p, nrm_p, sg)
        # 原始锚点 → 扰动轮廓
        mapp, audit = evaluate.map_to_estimate(pts, ring_p.points, s_p, {"k": b["kappa"]}, b["valid"])
        dk = mapp["k"] - a["kappa"]
        ok = mapp["valid"] & a["valid"] & np.isfinite(dk)
        absdk = np.abs(dk[ok])
        k0 = a["kappa"][a["valid"]]
        rows.append(
            dict(
                patient=name, ok=True, sigma=sg, spacing_mm=h, slice_index=qc.slice_index,
                n_anchor=len(pts), valid_frac=float(ok.mean()),
                dice=dice, hd95=hd95,
                kappa_median=float(np.median(k0)),
                kappa_median_abs=float(np.median(np.abs(k0))),
                kappa_iqr=float(np.percentile(k0, 75) - np.percentile(k0, 25)),
                dk_median_abs=float(np.median(absdk)) if len(absdk) else np.nan,
                dk_p90_abs=float(np.percentile(absdk, 90)) if len(absdk) else np.nan,
                dk_bias=float(np.mean(dk[ok])) if ok.any() else np.nan,
                offset_max=audit["offset_max"],
                area_mm2=qc.lv_area_mm2,
            )
        )
    return rows


def main():
    import pandas as pd
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))
    print(f"patients: {len(dirs)}", flush=True)
    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, dirs, chunksize=2), 1):
            rows.extend(r)
            if k % 20 == 0:
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "cases.parquet")
    df.to_csv(OUT / "cases.csv", index=False)
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "experiment": "E3-pilot",
                "stamp": STAMP,
                "reference": "R1 (same mask, locked pipeline)",
                "perturbation": {"type": "correlated normal", "rms_mm": RMS, "xi_mm": XI,
                                 "seed_rule": "patient_index + 20261216"},
                "sigma_grid": list(SIGMA_GRID),
                "n_patients": len(dirs),
                "runtime_s": round(time.time() - t0, 1),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    ok = df[df.ok]
    print("\n== median |Δκ| (mm^-1) by sigma ==")
    print(ok.groupby("sigma")[["dk_median_abs", "dk_p90_abs", "valid_frac", "kappa_iqr"]]
          .median().round(4).to_string())
    print(f"\nDice median {ok.dice.median():.4f}, HD95 median {ok.hd95.median():.3f}")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
