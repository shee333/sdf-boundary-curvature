#!/usr/bin/env python3
"""外部读者验证：QUBIQ 2021 肾脏 CT（24 例，3 位标注者）。

同一病例的三份人工轮廓给出真实的读者间边界差异。按与 ACDC 相同的管线，
在第一位读者的锚点上估计各带宽曲率，计算跨读者 SD 与连续稳定带宽。
肾脏边界曲率约 0.02–0.05 mm⁻¹，与左心室同一量级；CT 的层内间距为 1 mm。

输出：runs/qubiq_kidney_<stamp>/{cases.csv, summary.txt}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import Grid, evaluate, geometry, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "QUBIQ" / "kidney" / "Training"
OUT = ROOT / "runs" / f"qubiq_kidney_{time.strftime('%Y%m%d_%H%M%S')}"

SIGMAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
Z = 1.959964
EPS = (0.005, 0.01, 0.02)


def cont_root(sd_by_sigma, eps):
    ok = np.isfinite(sd_by_sigma) & (sd_by_sigma > 0)
    if ok.sum() < 3:
        return np.nan
    f = PchipInterpolator(np.log(np.asarray(SIGMAS)[ok]),
                          np.log(sd_by_sigma[ok]), extrapolate=False)
    g = np.exp(np.linspace(np.log(np.asarray(SIGMAS)[ok][0]),
                           np.log(np.asarray(SIGMAS)[ok][-1]), 400))
    v = np.exp(f(np.log(g)))
    m = Z * v <= eps
    return float(g[np.argmax(m)]) if m.any() else np.inf


def run_case(cdir: Path):
    name = cdir.name
    imgs = sorted(cdir.glob("task01_seg*.nii.gz"))
    if len(imgs) < 2:
        return None
    masks = []
    for p in imgs:
        import nibabel as nib
        a = np.asanyarray(nib.load(p).dataobj).squeeze()
        masks.append(a > 0)
    h = 1.0  # QUBIQ 肾脏 CT 已重采样为 1 mm 层内间距
    grid = Grid(masks[0].shape[0], masks[0].shape[1], (h, h))

    ref = masks[0]
    ring0 = sdf.main_ring(sdf.extract_rings(ref, grid))
    F0 = sdf.signed_edt(ref, grid)
    pts, nrm, s_anchor = sdf.anchors(ring0, 0.5)
    N, J = len(pts), len(SIGMAS)

    kappas = np.full((len(masks), N, J), np.nan)
    for k, m in enumerate(masks):
        if m.sum() == 0:
            continue
        ring = sdf.main_ring(sdf.extract_rings(m, grid))
        F = sdf.signed_edt(m, grid)
        pp, nn, sp = sdf.anchors(ring, 0.5)
        for j, sg in enumerate(SIGMAS):
            b = geometry.estimate_curve(F, grid, pp, nn, sg)
            mapp, _ = evaluate.map_to_estimate(pts, ring.points, sp,
                                               {"k": b["kappa"]}, b["valid"])
            kappas[k, :, j] = mapp["k"]
    sd = np.nanstd(kappas, axis=0, ddof=1)
    sd_med = np.nanmedian(sd, axis=0)
    kappa_ref = float(np.nanmedian(np.abs(kappas[0, :, SIGMAS.index(2.0)])))

    row = dict(patient=name, n_reader=len(masks), n_anchor=N,
               kappa_med=kappa_ref,
               dice_12=float(evaluate.dice(masks[0], masks[1])),
               dice_13=float(evaluate.dice(masks[0], masks[2])) if len(masks) > 2 else np.nan)
    for j, sg in enumerate(SIGMAS):
        row[f"sd_{sg:g}"] = float(sd_med[j])
    for eps in EPS:
        row[f"stab_{eps:g}"] = cont_root(sd_med, eps)
    rel = 0.2 * kappa_ref
    row["stab_rel0.2"] = cont_root(sd_med, rel)
    row["eps_rel0.2"] = rel
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for d in DATA.glob("case*") if d.is_dir())
    rows = []
    t0 = time.time()
    for d in dirs:
        try:
            r = run_case(d)
            if r:
                rows.append(r)
        except Exception as e:  # noqa: BLE001
            print("fail", d.name, e)
    df = pd.DataFrame(rows).sort_values("patient")
    df.to_csv(OUT / "cases.csv", index=False)
    lines = [f"n={len(df)} cases, readers=3, spacing=1 mm", ""]
    for eps in EPS:
        v = df[f"stab_{eps:g}"].replace(np.inf, np.nan).dropna()
        lines.append(f"eps={eps:g}: median {v.median():.2f} mm, IQR "
                     f"{v.quantile(.25):.2f}-{v.quantile(.75):.2f}, "
                     f"unreached {int(np.isinf(df[f'stab_{eps:g}']).sum())}")
    v = df["stab_rel0.2"].replace(np.inf, np.nan).dropna()
    lines.append(f"eps=0.2*kappa: median {v.median():.2f} mm, IQR "
                 f"{v.quantile(.25):.2f}-{v.quantile(.75):.2f}, "
                 f"unreached {int(np.isinf(df['stab_rel0.2']).sum())}")
    lines.append(f"kappa median {df.kappa_med.median():.4f} mm^-1, "
                 f"Dice reader1-2 {df.dice_12.median():.3f}")
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "QUBIQ kidney external readers", "n_cases": len(df),
         "readers": 3, "sigmas": list(SIGMAS), "z": Z,
         "source": "QUBIQ 2021 kidney CT training, task01"},
        indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
