#!/usr/bin/env python3
"""在患者自身稳定带宽处重新计算曲率，而不是在固定档间插值。

第二轮图 6 的幅度比与峰数比是按 log σ 插值得到的，峰数是整数，插值没有
物理意义。本脚本对每位患者取 ε=0.01 mm⁻¹ 的连续带宽 σ_stab，在该带宽
重新估计曲率并计峰；同时给出统一 4.6 mm 与固定 1.5 mm 的结果。

输出：runs/retention_exact_<stamp>/{patients.csv, summary.txt, paired.csv}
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
OUT = ROOT / "runs" / f"retention_exact_{time.strftime('%Y%m%d_%H%M%S')}"
PROM = 0.01
SELF = pd.read_csv(ROOT / "runs" / "continuous_20261216_112446" / "detail.csv")


def stats_at(mask, grid, sigma):
    ring = sdf.main_ring(sdf.extract_rings(mask, grid))
    F = sdf.signed_edt(mask, grid)
    pts, nrm, _ = sdf.anchors(ring, 0.5)
    b = geometry.estimate_curve(F, grid, pts, nrm, sigma)
    k = np.where(b["valid"], b["kappa"], np.nan)
    amp = np.nanpercentile(k, 95) - np.nanpercentile(k, 5)
    pk, _ = find_peaks(np.where(np.isfinite(k), k, 0.0), prominence=PROM)
    return float(amp), int(len(pk)), float(np.mean(np.isfinite(k)))


def run_one(pdir: Path):
    name = pdir.name
    ear = SELF[(SELF.source == "synthetic") & (SELF.method == "continuous") &
               (SELF.eps == 0.01) & (SELF.patient == name)]
    if len(ear) == 0:
        return None
    s_self = float(ear.sigma.iloc[0])
    if not np.isfinite(s_self):
        return None
    try:
        _, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    except Exception:  # noqa: BLE001
        return None
    a15, p15, v15 = stats_at(mask, grid, 1.5)
    a46, p46, v46 = stats_at(mask, grid, 4.6)
    a_self, p_self, v_self = stats_at(mask, grid, s_self)
    return {"patient": name, "sigma_self": s_self,
            "amp_1.5": a15, "peaks_1.5": p15, "valid_1.5": v15,
            "amp_4.6": a46, "peaks_4.6": p46, "valid_4.6": v46,
            "amp_self": a_self, "peaks_self": p_self, "valid_self": v_self,
            "amp_ret_46": a46 / a15, "peak_ret_46": p46 / max(p15, 1),
            "amp_ret_self": a_self / a15, "peak_ret_self": p_self / max(p15, 1)}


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
            if k % 25 == 0:
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values("patient")
    df.to_csv(OUT / "patients.csv", index=False)

    diff_a = df.amp_ret_self - df.amp_ret_46
    diff_p = df.peak_ret_self - df.peak_ret_46
    paired = pd.DataFrame([
        dict(metric="amplitude", median_self=df.amp_ret_self.median(),
             median_fixed=df.amp_ret_46.median(), diff_median=diff_a.median(),
             diff_q25=diff_a.quantile(.25), diff_q75=diff_a.quantile(.75)),
        dict(metric="peaks", median_self=df.peak_ret_self.median(),
             median_fixed=df.peak_ret_46.median(), diff_median=diff_p.median(),
             diff_q25=diff_p.quantile(.25), diff_q75=diff_p.quantile(.75)),
    ])
    paired.to_csv(OUT / "paired.csv", index=False)
    txt = (f"n={len(df)}\n"
           f"4.6 mm: amp {df.amp_ret_46.median():.4f}, peaks {df.peak_ret_46.median():.4f}\n"
           f"self:   amp {df.amp_ret_self.median():.4f} "
           f"[{df.amp_ret_self.quantile(.25):.4f}, {df.amp_ret_self.quantile(.75):.4f}], "
           f"peaks {df.peak_ret_self.median():.4f}\n"
           f"paired diff: amp {diff_a.median():+.4f} "
           f"[{diff_a.quantile(.25):+.4f}, {diff_a.quantile(.75):+.4f}], "
           f"peaks {diff_p.median():+.4f} "
           f"[{diff_p.quantile(.25):+.4f}, {diff_p.quantile(.75):+.4f}]\n"
           f"baseline zero peaks: {int((df['peaks_1.5'] == 0).sum())}\n"
           f"min valid fraction: {df[['valid_1.5','valid_4.6','valid_self']].min().min():.3f}\n")
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "retention_exact", "prominence": PROM,
         "sigmas": {"fixed": 4.6, "baseline": 1.5, "self": "per-patient root"},
         "source_bandwidth": "continuous_20261216_112446"}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
