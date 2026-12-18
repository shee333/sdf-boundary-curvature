#!/usr/bin/env python3
"""分层尺度图，等副本数：每种相关长度各 24 份。

第二轮的表 6 中单层只有 8 份副本、混合为 24 份，混合值偏高可能来自副本数
而非相关长度组成。本脚本为三种 ξ 各生成 24 份（每例 72 份），使各层与混合
在相同副本数下比较。随机流按病例与 ξ 固定。

输出：runs/scalemap_xi24_<stamp>/{patients.csv, summary_xi.csv}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdfgeo import evaluate, geometry, io_cmr, perturbation, sdf  # noqa: E402
from run_scale_map import RMS_INNER, SIGMAS, XI_LIB, Z  # noqa: E402
from run_scale_map_strat import cont_bandwidth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"scalemap_xi24_{time.strftime('%Y%m%d_%H%M%S')}"
K = 24
EPS_LIST = (0.005, 0.01, 0.02, 0.04)


def run_one(pdir: Path):
    name = pdir.name
    try:
        img, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    except Exception:  # noqa: BLE001
        return None
    main = sdf.main_ring(sdf.extract_rings(mask, grid))
    pts, _, _ = sdf.anchors(main, 0.5)
    N, J = len(pts), len(SIGMAS)
    S = {}
    for xi in XI_LIB:
        rng = np.random.default_rng(int(name[7:]) + int(xi * 1000) + 424242)
        arr = np.full((K, N, J), np.nan)
        for k in range(K):
            mp, _, _, _, _ = perturbation.perturb_mask(main.points, main.normal, grid,
                                                       RMS_INNER, xi, rng)
            Fp = sdf.signed_edt(mp, grid)
            rp = sdf.main_ring(sdf.extract_rings(mp, grid))
            pp, nn, sp = sdf.anchors(rp, 0.5)
            for j, sg in enumerate(SIGMAS):
                b = geometry.estimate_curve(Fp, grid, pp, nn, sg)
                mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp,
                                                   {"k": b["kappa"]}, b["valid"])
                arr[k, :, j] = mapp["k"]
        S[xi] = np.nanstd(arr, axis=0)
    # 等副本数下的混合：三层方差按等权平均，再开方
    mix = np.sqrt(np.mean([S[xi] ** 2 for xi in XI_LIB], axis=0))
    row = dict(patient=name, spacing_mm=float(grid.hx), n_anchor=N)
    for tag, sd in [("mix", mix)] + [(f"xi{xi:g}", S[xi]) for xi in XI_LIB]:
        for eps in EPS_LIST:
            row[f"cont_{tag}_{eps:g}"] = cont_bandwidth(sd, eps)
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
            print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    pat = pd.DataFrame(rows).sort_values("patient")
    pat.to_csv(OUT / "patients.csv", index=False)

    rng = np.random.default_rng(20261217)
    out = []
    for tag in ["mix"] + [f"xi{xi:g}" for xi in XI_LIB]:
        for eps in EPS_LIST:
            v = pat[f"cont_{tag}_{eps:g}"].astype(float)
            fin = v[np.isfinite(v)]
            bs = [np.median(rng.choice(fin.values, len(fin))) for _ in range(5000)] if len(fin) else [np.nan]
            out.append(dict(stratum=tag, eps=eps, n=len(v),
                            unreached=int(np.isinf(v).sum()),
                            median=float(fin.median()) if len(fin) else np.nan,
                            q25=float(fin.quantile(.25)) if len(fin) else np.nan,
                            q75=float(fin.quantile(.75)) if len(fin) else np.nan,
                            ci_lo=float(np.percentile(bs, 2.5)),
                            ci_hi=float(np.percentile(bs, 97.5))))
    s = pd.DataFrame(out)
    s.to_csv(OUT / "summary_xi.csv", index=False)
    print(s.round(3).to_string(index=False))
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "scale_map equal-K per stratum", "k_per_xi": K,
         "xi": list(XI_LIB), "rms": RMS_INNER, "sigmas": list(SIGMAS), "z": Z,
         "mix": "sqrt(mean of stratum variances), each K=24"}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
