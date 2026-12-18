#!/usr/bin/env python3
"""多层检验：基底、中间、心尖三层上的观察者集合。

主分析只取舒张末期中段。本脚本在 30 例的基底层、中间层和心尖层上重复
5 观察者集合（Otsu + 不同预平滑），计算各层的观察者间曲率标准差与连续
稳定带宽，用于判断中段结果是否依赖切片位置。

输出：runs/multislice_<stamp>/slices.csv、summary.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import Grid, evaluate, geometry, io_cmr, sdf  # noqa: E402
from scripts.run_observer_pairs import SMOOTH_PX, SIGMAS, ac_length, segmenting  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"multislice_{time.strftime('%Y%m%d_%H%M%S')}"
EPS = (0.005, 0.01, 0.02, 0.04)
Z = 1.959964
N_PATIENTS = 30


def load_slice(pdir: Path, which: str):
    name = pdir.name
    info = {}
    for line in (pdir / "Info.cfg").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    frame = int(info.get("ED", 1))
    data, affine, zooms = io_cmr.load_nifti(pdir / f"{name}_frame{frame:02d}.nii.gz")
    gt, _, _ = io_cmr.load_nifti(pdir / f"{name}_frame{frame:02d}_gt.nii.gz")
    ax = int(np.argmax(zooms))
    h_row, h_col, _, _, _ = io_cmr.inplane_spacing(affine, zooms, ax)
    g3 = np.moveaxis(gt, ax, 0)
    idx = np.where((g3 == io_cmr.LV_LABEL).any(axis=(1, 2)))[0]
    if len(idx) < 3:
        return None
    k = {"basal": idx[0], "mid": idx[(len(idx) - 1) // 2], "apical": idx[-1]}[which]
    mask = np.take(gt, k, axis=ax) == io_cmr.LV_LABEL
    img = np.take(data, k, axis=ax).astype(float)
    grid = Grid(mask.shape[0], mask.shape[1], (h_row, h_col))
    return img, mask, grid, k


def process_slice(img, mask, grid, k, which, name):
    ring0 = sdf.main_ring(sdf.extract_rings(mask, grid))
    F0 = sdf.signed_edt(mask, grid)
    pts, nrm, _ = sdf.anchors(ring0, 0.5)
    kappas = {}
    for sm in SMOOTH_PX:
        o = segmenting(img, mask, sm)
        ring = sdf.main_ring(sdf.extract_rings(o, grid))
        F = sdf.signed_edt(o, grid)
        pp, nn, sp = sdf.anchors(ring, 0.5)
        ks = {}
        for sg in SIGMAS:
            b = geometry.estimate_curve(F, grid, pp, nn, sg)
            mapp, _ = evaluate.map_to_estimate(pts, ring.points, sp,
                                               {"k": b["kappa"]}, b["valid"])
            ks[sg] = mapp["k"]
        kappas[sm] = ks
    row = dict(patient=name, slice=which, slice_index=int(k),
               spacing_mm=float(grid.hx), n_anchor=int(len(pts)))
    for sg in SIGMAS:
        K = np.vstack([kappas[sm][sg] for sm in SMOOTH_PX])
        row[f"sd_{sg:g}"] = float(np.nanmedian(np.nanstd(K, axis=0, ddof=1)))
    sd = np.array([row[f"sd_{sg:g}"] for sg in SIGMAS])
    ok = np.isfinite(sd) & (sd > 0)
    if ok.sum() >= 3:
        f = PchipInterpolator(np.log(np.array(SIGMAS)[ok]), np.log(sd[ok]), extrapolate=False)
        gridx = np.exp(np.linspace(np.log(np.array(SIGMAS)[ok][0]),
                                   np.log(np.array(SIGMAS)[ok][-1]), 400))
        val = np.exp(f(np.log(gridx)))
        for eps in EPS:
            m = Z * val <= eps
            row[f"stab_{eps:g}"] = float(gridx[np.argmax(m)]) if m.any() else np.inf
    return row


def run_one(pdir: Path):
    rows = []
    for which in ("basal", "mid", "apical"):
        try:
            got = load_slice(pdir, which)
            if got is None:
                continue
            img, mask, grid, k = got
            rows.append(process_slice(img, mask, grid, k, which, pdir.name))
        except Exception:  # noqa: BLE001
            continue
    return rows


def main():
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
    df = pd.DataFrame(rows).sort_values(["patient", "slice"])
    df.to_csv(OUT / "slices.csv", index=False)
    print(df.groupby("slice")[[f"stab_{e:g}" for e in EPS]].median().round(2).to_string())
    print("\npatients per slice:", df.groupby("slice").patient.nunique().to_dict())
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "multislice", "n_patients": N_PATIENTS,
         "slices": ["basal", "mid", "apical"], "sigmas": list(SIGMAS),
         "observers": list(SMOOTH_PX)}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
