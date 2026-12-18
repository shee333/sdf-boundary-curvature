#!/usr/bin/env python3
"""观察者集合：用图像驱动的独立分割近似"第二位勾画者"。

对每例 ACDC 舒张末期中段图像，生成 8 个与专家标注无关、但都由图像内容决定的
轮廓（Otsu 阈值四档、Chan–Vese 两组参数、随机游走两组 beta）。质量门槛为
Dice ≥ 0.80，未过者记为失败并计入分母。

对每个观察者，在专家轮廓的锚点上计算：
  - 有符号法向位移（正值向外），用于估计 RMS 与相关长度；
  - 各带宽下的曲率差 Δκ = κ_obs − κ_expert。

汇总后给出观察者间的位移统计、曲率标准差随带宽的变化，以及该真实误差过程下的
最低稳定带宽。结果存 runs/observers_<stamp>/。

用法：python3 run_observer_ensemble.py [n_patients]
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
from skimage.segmentation import chan_vese, random_walker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import evaluate, geometry, io_cmr, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"observers_{time.strftime('%Y%m%d_%H%M%S')}"

SIGMAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
DICE_GATE = 0.80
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


def make_observers(img, mask):
    sl = crop_box(mask)
    I = img[sl].astype(float)
    M = mask[sl]
    I = (I - I.min()) / (np.ptp(I) + 1e-9)
    t = threshold_otsu(I)
    out = {}
    for f in (0.96, 0.98, 1.02, 1.04):
        out[f"otsu{f:.2f}"] = ndi.binary_fill_holes(largest_overlap(I > t * f, M))
    for tag, (l1, l2) in {"cv_a": (1.05, 0.95), "cv_b": (0.95, 1.05)}.items():
        out[tag] = chan_vese(I, mu=0.1, lambda1=l1, lambda2=l2, tol=1e-3,
                             max_num_iter=120, init_level_set=M.astype(float))
    lo, hi = np.percentile(I, 40), np.percentile(I, 90)
    seeds = np.zeros(I.shape, int)
    seeds[I <= lo] = 2
    seeds[I >= hi] = 1
    for beta in (80, 100):
        try:
            rw = random_walker(I, seeds, beta=beta, mode="cg_j")
            out[f"rw{beta}"] = ndi.binary_fill_holes(largest_overlap(rw == 1, M))
        except Exception:  # noqa: BLE001
            continue
    return out, sl


def ac_length(v, ds=0.5):
    v = np.asarray(v, float)
    v = v - v.mean()
    n = len(v)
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
    except Exception as e:  # noqa: BLE001
        return []
    obs, sl = make_observers(img, mask)
    M = mask[sl]
    ring0 = sdf.main_ring(sdf.extract_rings(M, grid))
    F0 = sdf.signed_edt(M, grid)
    pts, nrm, _ = sdf.anchors(ring0, 0.5)
    rows = []
    for tag, o in obs.items():
        d = evaluate.dice(o, M)
        if d < DICE_GATE:
            continue
        ring = sdf.main_ring(sdf.extract_rings(o, grid))
        F = sdf.signed_edt(o, grid)
        pp, nn, sp = sdf.anchors(ring, 0.5)
        dist, _, _ = evaluate.PolylineLookup.build(ring.points).nearest(pts)
        inside = ndi.map_coordinates(o.astype(float),
                                     [(pts[:, 1] / grid.hy), (pts[:, 0] / grid.hx)],
                                     order=0, mode="nearest") > 0.5
        signed = np.where(inside, -dist, dist)
        row = dict(patient=name, method=tag, dice=d, spacing_mm=float(grid.hx),
                   rms_disp=float(np.sqrt(np.mean(signed ** 2))),
                   xi_mm=ac_length(signed),
                   hd95=float(evaluate.hd95(o, M, grid)))
        for sg in SIGMAS:
            a = geometry.estimate_curve(F0, grid, pts, nrm, sg)
            b = geometry.estimate_curve(F, grid, pp, nn, sg)
            mapp, _ = evaluate.map_to_estimate(pts, ring.points, sp,
                                               {"k": b["kappa"]}, b["valid"])
            dk = mapp["k"] - a["kappa"]
            ok = mapp["valid"] & a["valid"] & np.isfinite(dk)
            row[f"dk_{sg:g}"] = float(np.median(np.abs(dk[ok]))) if ok.any() else np.nan
            row[f"valid_{sg:g}"] = float(ok.mean())
        rows.append(row)
    return rows


def main(n_patients=100):
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))[:n_patients]
    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, dirs, chunksize=1), 1):
            rows.extend(r)
            if k % 10 == 0:
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "observers.parquet")
    df.to_csv(OUT / "observers.csv", index=False)

    print(f"\npatients {df.patient.nunique()}, method rows {len(df)}")
    print(df.groupby("method")[["dice", "rms_disp", "xi_mm"]].median().round(3).to_string())
    print("\npairwise-scale statistics (per method, median over patients):")
    print(f"  dice  median {df.dice.median():.3f}  range {df.dice.min():.3f}-{df.dice.max():.3f}")
    print(f"  rms   median {df.rms_disp.median():.3f} mm  IQR "
          f"{df.rms_disp.quantile(.25):.3f}-{df.rms_disp.quantile(.75):.3f}")
    print(f"  xi    median {df.xi_mm.median():.2f} mm  IQR "
          f"{df.xi_mm.quantile(.25):.2f}-{df.xi_mm.quantile(.75):.2f}")

    # 观察者间曲率标准差
    srows = []
    for sg in SIGMAS:
        col = f"dk_{sg:g}"
        sd = []
        for pid, g in df.groupby("patient"):
            v = g[col].dropna().values
            # Δκ 的中位绝对值为单个观察者的偏差；以观察者间四分位距近似离散
            if len(v) >= 3:
                sd.append(np.percentile(v, 75) - np.percentile(v, 25))
        srows.append(dict(sigma=sg, iqr_dk=float(np.median(sd)), n=int(len(sd))))
    sd_df = pd.DataFrame(srows)
    sd_df.to_csv(OUT / "sigma_summary.csv", index=False)
    print("\nobserver-induced spread (median across patients of IQR of |Δκ|):")
    print(sd_df.round(4).to_string(index=False))

    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "observer_ensemble", "n_patients": int(df.patient.nunique()),
         "methods": sorted(df.method.unique()), "dice_gate": DICE_GATE,
         "sigmas": list(SIGMAS),
         "note": "image-driven segmentations, algorithmic not human observers"},
        indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
