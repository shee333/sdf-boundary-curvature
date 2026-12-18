#!/usr/bin/env python3
"""观察者集合的失败规则敏感性：剔除 Dice < 0.70 的设置。

第二轮评审要求交代失败规则。原分析保留全部五个预平滑设置，其中部分
Otsu 轮廓与专家重叠很低（最低 Dice 0.51），会抬高观察者间标准差。
本脚本按预先写明的规则剔除 Dice < 0.70 的设置，每例至少保留 3 个设置，
否则整例排除；重新计算观察者间 SD 与稳定带宽。

输出：runs/observers_filt_<stamp>/observers_filt.csv、summary.csv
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdfgeo import evaluate, geometry, io_cmr, sdf  # noqa: E402
from run_observer_pairs import SIGMAS, SMOOTH_PX, Z, segmenting  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"observers_filt_{time.strftime('%Y%m%d_%H%M%S')}"
EPS = (0.005, 0.01, 0.02, 0.04)
MIN_DICE = 0.70
MIN_LEVELS = 3


def cont_root(sd, eps):
    ok = np.isfinite(sd) & (sd > 0)
    if ok.sum() < 3:
        return np.nan
    f = PchipInterpolator(np.log(np.asarray(SIGMAS)[ok]), np.log(sd[ok]), extrapolate=False)
    g = np.exp(np.linspace(np.log(np.asarray(SIGMAS)[ok][0]),
                           np.log(np.asarray(SIGMAS)[ok][-1]), 400))
    v = np.exp(f(np.log(g)))
    m = Z * v <= eps
    return float(g[np.argmax(m)]) if m.any() else np.inf


def run_one(pdir: Path):
    name = pdir.name
    try:
        img, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    except Exception:  # noqa: BLE001
        return None
    ring0 = sdf.main_ring(sdf.extract_rings(mask, grid))
    pts, _, _ = sdf.anchors(ring0, 0.5)
    kappas, kept = {}, []
    for sm in SMOOTH_PX:
        o = segmenting(img, mask, sm)
        d = evaluate.dice(o, mask)
        if d < MIN_DICE:
            continue
        kept.append(sm)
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
    if len(kept) < MIN_LEVELS:
        return dict(patient=name, n_levels=len(kept), excluded=True)
    row = dict(patient=name, n_levels=len(kept), excluded=False,
               levels=";".join(f"{x:g}" for x in kept))
    for sg in SIGMAS:
        K = np.vstack([kappas[sm][sg] for sm in kept])
        row[f"sd_{sg:g}"] = float(np.nanmedian(np.nanstd(K, axis=0, ddof=1)))
    sd = np.array([row[f"sd_{sg:g}"] for sg in SIGMAS])
    for eps in EPS:
        row[f"stab_{eps:g}"] = cont_root(sd, eps)
    return row


def main():
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))
    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, dirs, chunksize=1), 1):
            if r:
                rows.append(r)
            if k % 20 == 0:
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values("patient")
    df.to_csv(OUT / "observers_filt.csv", index=False)
    good = df[~df.excluded]
    summ = []
    for eps in EPS:
        v = good[f"stab_{eps:g}"].replace(np.inf, np.nan).dropna()
        summ.append(dict(eps=eps, n=len(v), median=float(v.median()),
                         q25=float(v.quantile(.25)), q75=float(v.quantile(.75)),
                         unreached=int(np.isinf(good[f"stab_{eps:g}"]).sum())))
    pd.DataFrame(summ).to_csv(OUT / "summary.csv", index=False)
    print("kept levels:", good.n_levels.value_counts().sort_index().to_dict())
    print("excluded patients:", int(df.excluded.sum()))
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "observers_filtered", "min_dice": MIN_DICE,
         "min_levels": MIN_LEVELS, "smooth_px": list(SMOOTH_PX),
         "sigmas": list(SIGMAS), "z": Z}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
