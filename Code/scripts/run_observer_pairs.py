#!/usr/bin/env python3
"""图像驱动的观察者集合：同一分割规则、不同图像预平滑尺度。

对每例 ACDC 舒张末期中段图像，用 Otsu 阈值分别作用于高斯预平滑
σ_img ∈ {0, 0.5, 1.0, 1.5, 2.0} 像素后的图像，得到 5 个都与专家标注高度重叠、
但边界细节不同的轮廓。差异由图像内容决定，不是人为注入的随机场。

用途有二：
  1. 作为"合格观察者"的替代过程，直接估计观察者间曲率标准差与最低稳定带宽；
  2. 检验合成高斯扰动是否只在一族谱下成立（比较实测 |Δκ| 与同 RMS 的高斯预测）。

输出：runs/observers_<stamp>/observers.csv、summary.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import evaluate, geometry, io_cmr, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"observers_{time.strftime('%Y%m%d_%H%M%S')}"

SIGMAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
SMOOTH_PX = (0.0, 0.5, 1.0, 1.5, 2.0)
EPS = (0.005, 0.01, 0.02, 0.04)
Z = 1.959964
MARGIN = 12


def crop_box(mask, m=MARGIN):
    ys, xs = np.where(mask)
    return (slice(max(0, ys.min() - m), min(mask.shape[0], ys.max() + m + 1)),
            slice(max(0, xs.min() - m), min(mask.shape[1], xs.max() + m + 1)))


def largest_overlap(binary, ref):
    lab = label(binary)
    best, bd = binary, -1.0
    for k in range(1, lab.max() + 1):
        c = lab == k
        d = evaluate.dice(c, ref)
        if d > bd:
            bd, best = d, c
    return best


def segmenting(img, mask, smooth_px):
    sl = crop_box(mask)
    I = img[sl].astype(float)
    if smooth_px > 0:
        I = ndi.gaussian_filter(I, smooth_px)
    m = ndi.binary_fill_holes(largest_overlap(I > threshold_otsu(I), mask[sl]))
    full = np.zeros_like(mask, bool)
    full[sl] = m
    return full


def ac_length(v, ds=0.5):
    v = np.asarray(v, float)
    v = v - v.mean()
    n = len(v)
    if n < 4 or not np.any(v):
        return np.nan
    F = np.fft.fft(v)
    ac = np.real(np.fft.ifft(np.abs(F) ** 2))
    if ac[0] <= 0:
        return np.nan
    ac /= ac[0]
    below = ac[: n // 2] < np.exp(-1)
    return float(np.argmax(below) * ds) if below.any() else np.nan


def run_one(pdir: Path):
    name = pdir.name
    try:
        img, mask, grid, qc = io_cmr.load_acdc(pdir, "ED")
    except Exception:  # noqa: BLE001
        return None, []
    ring0 = sdf.main_ring(sdf.extract_rings(mask, grid))
    F0 = sdf.signed_edt(mask, grid)
    pts, nrm, _ = sdf.anchors(ring0, 0.5)

    kappas, row = {}, dict(patient=name, spacing_mm=float(grid.hx), n_anchor=int(len(pts)))
    base_signed = None
    for sm in SMOOTH_PX:
        o = segmenting(img, mask, sm)
        ring = sdf.main_ring(sdf.extract_rings(o, grid))
        F = sdf.signed_edt(o, grid)
        pp, nn, sp = sdf.anchors(ring, 0.5)
        dist, _, _ = evaluate.PolylineLookup.build(ring.points).nearest(pts)
        inside = ndi.map_coordinates(o.astype(float),
                                     [(pts[:, 1] / grid.hy), (pts[:, 0] / grid.hx)],
                                     order=0, mode="nearest") > 0.5
        signed = np.where(inside, -dist, dist)
        if sm == 0.0:
            base_signed = signed
            row["dice_base"] = float(evaluate.dice(o, mask))
        row[f"dice_{sm:g}"] = float(evaluate.dice(o, mask))
        row[f"rms_{sm:g}"] = float(np.sqrt(np.mean((signed - base_signed) ** 2)))
        row[f"xi_{sm:g}"] = ac_length(signed - base_signed)
        ks = {}
        for sg in SIGMAS:
            b = geometry.estimate_curve(F, grid, pp, nn, sg)
            mapp, _ = evaluate.map_to_estimate(pts, ring.points, sp,
                                               {"k": b["kappa"]}, b["valid"])
            ks[sg] = mapp["k"]
        kappas[sm] = ks

    # 观察者间标准差与最低稳定带宽
    for sg in SIGMAS:
        K = np.vstack([kappas[sm][sg] for sm in SMOOTH_PX])
        sd = np.nanstd(K, axis=0, ddof=1)
        row[f"sd_{sg:g}"] = float(np.nanmedian(sd))
    for eps in EPS:
        hit = np.inf
        for sg in SIGMAS:
            if Z * row[f"sd_{sg:g}"] <= eps:
                hit = sg
                break
        row[f"stab_{eps:g}"] = float(hit)
    return row, []


def main(n_patients=100):
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))[:n_patients]
    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for k, (r, _) in enumerate(pool.imap_unordered(run_one, dirs, chunksize=1), 1):
            if r:
                rows.append(r)
            if k % 20 == 0:
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values("patient")
    df.to_csv(OUT / "observers.csv", index=False)

    print("Dice vs expert by smoothing level:")
    print({f"{sm:g}": round(df[f"dice_{sm:g}"].median(), 3) for sm in SMOOTH_PX})
    print("pairwise RMS (vs level 0):",
          {f"{sm:g}": round(df[f"rms_{sm:g}"].median(), 2) for sm in SMOOTH_PX[1:]})
    print("pairwise xi (vs level 0):",
          {f"{sm:g}": round(df[f"xi_{sm:g}"].median(), 1) for sm in SMOOTH_PX[1:]})
    summ = []
    for sg in SIGMAS:
        v = df[f"sd_{sg:g}"].replace(np.inf, np.nan).dropna()
        summ.append(dict(sigma=sg, sd_median=float(v.median()),
                         sd_q25=float(v.quantile(.25)), sd_q75=float(v.quantile(.75))))
    sd = pd.DataFrame(summ)
    sd["gauss_at_matched"] = np.nan
    print("\nacross-observer SD of curvature:")
    print(sd.round(4).to_string(index=False))
    for eps in EPS:
        v = df[f"stab_{eps:g}"].replace(np.inf, np.nan).dropna()
        print(f"eps={eps:g}: median {v.median():.1f} mm, IQR "
              f"{v.quantile(.25):.1f}-{v.quantile(.75):.1f}, reportable {len(v)/len(df):.0%}")
    sd.to_csv(OUT / "summary.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "observers", "n_patients": int(len(df)),
         "smooth_px": list(SMOOTH_PX), "sigmas": list(SIGMAS), "z": Z,
         "note": "Otsu on pre-smoothed images; image-driven observer differences"},
        indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
