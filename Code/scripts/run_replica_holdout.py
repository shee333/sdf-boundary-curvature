#!/usr/bin/env python3
"""复验：用另一批独立扰动副本检验选出的带宽是否仍达标（探索性）。

前 20 例 ACDC，每例 3 组互不重叠的副本，每组 24 份（ξ=1.5/3/6 各 8 份，
组间随机流独立）：组 1 定带宽、组 2 在同一带宽检验 U 是否仍达标、组 3
重复检查；比较 M1 与 M3（同一患者、同一副本、同一带宽）。

定义：U(σ)=1.96×中位锚点 SD（组内 24 份，ddof=1）；选尺在 log σ–log U 上
PCHIP 求 U(σ)=ε 的最小正根 σ*（σ*≥1 mm）；σ* 代回估计器，在组 1/2/3 的
24 份副本上直接计算 U(σ*)。R 由原掩膜在 σ* 处直接估计（相对 1.5 mm）。

输出：runs/replica_holdout_<stamp>/{patients.csv, summary.txt, manifest.json}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import evaluate, geometry, io_cmr, methods, perturbation, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"replica_holdout_{time.strftime('%Y%m%d_%H%M%S')}"
Z = 1.959964
PROM = 0.01
RMS_INNER = 0.35
XI_LIB = (1.5, 3.0, 6.0)
N_PAT = 20
K_GROUP = 24
EPS_LIST = (0.01, 0.02, 0.04)
GRID = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0])


def amppeaks(k):
    ok = np.isfinite(k)
    if ok.sum() < 5:
        return np.nan, 0
    kk = np.where(ok, k, 0.0)
    a = float(np.nanpercentile(k, 95) - np.nanpercentile(k, 5))
    pk, _ = find_peaks(kk, prominence=PROM)
    return a, int(len(pk))


def run_one(pdir: Path):
    name = pdir.name
    try:
        img, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    except Exception:  # noqa: BLE001
        return None
    ring0 = sdf.main_ring(sdf.extract_rings(mask, grid))
    pts, _, _ = sdf.anchors(ring0, 0.5)
    F0 = sdf.signed_edt(mask, grid)
    N = len(pts)
    work0 = methods.prepare_contour(ring0, 0.5)

    # 原掩膜上各方法各参数的曲率（基准与保留率）
    base = {}
    for m in ("M1", "M3"):
        prep = {"F": F0, "work": work0}
        base[m] = {}
        for p in GRID:
            est = methods.estimate_mask(mask, grid, m, float(p), prepared=prep)
            base[m][float(p)] = np.where(est["valid"], est["kappa"], np.nan)
    amp15, pk15 = amppeaks(base["M1"][1.5])

    rng = np.random.default_rng(int(name[7:]) * 100003 + 909091)
    groups = []
    for g in range(3):
        reps = []
        for xi in XI_LIB:
            for k in range(8):
                mp, _, _, _, _ = perturbation.perturb_mask(ring0.points, ring0.normal, grid, RMS_INNER, xi, rng)
                try:
                    rp = sdf.main_ring(sdf.extract_rings(mp, grid))
                except Exception:  # noqa: BLE001
                    continue
                reps.append((mp, rp))
        groups.append(reps)

    out_rows = []
    for m in ("M1", "M3"):
        # 每组每网格参数：估计并映射到参考锚点
        Ugrid = np.full((3, len(GRID)), np.nan)
        kv = {(g, float(p)): np.full((K_GROUP, N), np.nan) for g in range(3) for p in GRID}
        for g in range(3):
            for i, (mp, rp) in enumerate(groups[g]):
                prep = {"work": methods.prepare_contour(rp, 0.5)}
                for p in GRID:
                    est = methods.estimate_mask(mp, grid, m, float(p), prepared=prep)
                    mapp, _ = evaluate.map_to_estimate(pts, rp.points, est["s"], {"k": est["kappa"]}, est["valid"])
                    kv[(g, float(p))][i] = mapp["k"]
            for ip, p in enumerate(GRID):
                sd = np.nanstd(kv[(g, float(p))], axis=0, ddof=1)
                Ugrid[g, ip] = Z * float(np.nanmedian(sd))
        for eps in EPS_LIST:
            row = dict(patient=name, method=m, eps=eps)
            ok = np.isfinite(Ugrid[0]) & (Ugrid[0] > 0)
            sig = np.nan
            if ok.sum() >= 3 and (Ugrid[0] <= eps).any():
                f = PchipInterpolator(np.log(GRID[ok]), np.log(Ugrid[0][ok]), extrapolate=False)
                gg = np.exp(np.linspace(np.log(GRID[ok][0]), np.log(GRID[ok][-1]), 2000))
                vv = np.exp(f(np.log(gg)))
                mm = vv <= eps
                sig = float(gg[np.argmax(mm)]) if mm.any() else np.inf
                if sig < 1.01:
                    sig = 1.0
            elif ok.sum() >= 3:
                sig = np.inf
            row["sigma_sel"] = sig
            row["reached_select"] = bool(np.isfinite(sig))
            # 在该带宽上对三组直接重新估计
            if np.isfinite(sig):
                for g in range(3):
                    K = np.full((K_GROUP, N), np.nan)
                    for i, (mp, rp) in enumerate(groups[g]):
                        prep = {"work": methods.prepare_contour(rp, 0.5)}
                        est = methods.estimate_mask(mp, grid, m, float(sig), prepared=prep)
                        mapp, _ = evaluate.map_to_estimate(pts, rp.points, est["s"], {"k": est["kappa"]}, est["valid"])
                        K[i] = mapp["k"]
                    sd = np.nanstd(K, axis=0, ddof=1)
                    u = Z * float(np.nanmedian(sd))
                    row[f"U{g+1}"] = u
                    row[f"verify{g+1}"] = bool(u <= eps)
                prep = {"F": F0, "work": work0}
                est = methods.estimate_mask(mask, grid, m, float(sig), prepared=prep)
                a, pk = amppeaks(np.where(est["valid"], est["kappa"], np.nan))
                row["amp_ret"] = a / amp15 if amp15 > 0 else np.nan
                row["peak_ret"] = pk / pk15 if pk15 > 0 else np.nan
                row["peaks_at_sel"] = pk
            else:
                for g in range(3):
                    row[f"U{g+1}"] = np.nan
                    row[f"verify{g+1}"] = False
                row["amp_ret"] = np.nan
                row["peak_ret"] = np.nan
                row["peaks_at_sel"] = 0
            out_rows.append(row)
    return out_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import multiprocessing as mp
    dirs = sorted(DATA.glob("patient*"))[:N_PAT]
    t0 = time.time()
    rows = []
    with mp.Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, dirs, chunksize=1), 1):
            if r:
                rows.extend(r)
            print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values(["eps", "method", "patient"])
    df.to_csv(OUT / "patients.csv", index=False)
    lines = ["复验：独立副本 8+8+8 分组（前 20 例；探索性）", ""]
    for (m, eps), g in df.groupby(["method", "eps"]):
        n = len(g)
        rs = g.reached_select
        v2 = rs & g.verify2; v3 = rs & g.verify3
        lines.append(
            f"{m} eps={eps:g}: n={n}, reached_select={int(rs.sum())}, verify2_passed={int(v2.sum())} "
            f"({100*v2.sum()/max(int(rs.sum()),1):.0f}% of reached), verify3_passed={int(v3.sum())}, "
            f"not_reached={int((~rs).sum())}, not_computable=0, "
            f"U1 med {g.U1.median():.4f}, U2 med {g.U2.median():.4f}, U3 med {g.U3.median():.4f}, "
            f"amp_ret {g.amp_ret.median():.3f}, peak_ret {g.peak_ret.median():.3f}, "
            f"sigma_sel {g.sigma_sel.replace(np.inf, np.nan).median():.2f}")
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "held-out replica re-verification (exploratory)",
         "n_patients": N_PAT, "groups": "8+8+8 per xi stratum, mixed to K=24",
         "rms": RMS_INNER, "xi": list(XI_LIB), "grid": list(GRID),
         "eps": list(EPS_LIST), "Z": Z, "prom": PROM,
         "seed": "patient_idx*100003 + 909091; independent batch"}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
