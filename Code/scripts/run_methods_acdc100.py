#!/usr/bin/env python3
"""跨方法验证（100 例）：M1 与 M3 在同一批 24 份副本上的稳定性—结构曲线。

对 100 例 ACDC 舒张末期中段掩膜，各方法使用各自参数网格（参数含义不同，
不直接比较参数值），在相同 24 份合成扰动副本（RMS 0.35 mm，ξ=1.5/3/6 各
8 份，种子规则与 scalemapstrat 相同）上计算：
  U_i(σ) = 1.96 × 患者内各锚点跨副本样本 SD 的中位数
  R_i(σ) = 原掩膜曲率幅度 (P95−P5) 在 σ 下 / 1.5 mm 下的比值
  peaks 同样以 1.5 mm 的峰数为基准（另记绝对幅度与峰数）
逐例输出 curves 长表：patient, method, param, U, amp_abs, amp_ret, peaks,
peak_ret, valid_frac。

输出：runs/methods_acdc100_<stamp>/{curves.csv, summary.txt, manifest.json}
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdfgeo import evaluate, geometry, io_cmr, methods, perturbation, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"methods_acdc100_{time.strftime('%Y%m%d_%H%M%S')}"
Z = 1.959964
PROM = 0.01
RMS_INNER = 0.35
XI_LIB = (1.5, 3.0, 6.0)
K = 24
PARAMS = {"M1": [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0],
          "M3": [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]}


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
    pts, nrm, _ = sdf.anchors(ring0, 0.5)
    N = len(pts)
    F0 = sdf.signed_edt(mask, grid)
    # 原掩膜上各方法、各参数的曲率（直接估计，与 retention/scalemapstrat 一致）
    base = {}
    for m, ps in PARAMS.items():
        base[m] = {}
        for p in ps:
            r = geometry.estimate_curve(F0, grid, pts, nrm, p) if m == "M1" else None
            if m == "M1":
                base[m][p] = np.where(r["valid"], r["kappa"], np.nan)
            else:
                # M3 在轮廓等弧长重采样上计算后映射到锚点：与 methods.estimate_mask 一致
                est = methods.estimate_mask(mask, grid, m, p, prepared={"F": F0, "work": methods.prepare_contour(ring0, 0.5)})
                base[m][p] = np.where(est["valid"], est["kappa"], np.nan)
    # 副本
    seed = int(name[7:]) + 7727
    rng = np.random.default_rng(seed)
    reps = {(m, p): np.full((K, N), np.nan) for m in PARAMS for p in PARAMS[m]}
    for k in range(K):
        xi = XI_LIB[k % len(XI_LIB)]
        mp, _, _, _, _ = perturbation.perturb_mask(ring0.points, ring0.normal, grid, RMS_INNER, xi, rng)
        try:
            rp = sdf.main_ring(sdf.extract_rings(mp, grid))
        except Exception:  # noqa: BLE001
            continue
        Fp = sdf.signed_edt(mp, grid)
        for m in PARAMS:
            prep = {"F": Fp, "work": methods.prepare_contour(rp, 0.5)}
            for p in PARAMS[m]:
                est = methods.estimate_mask(mp, grid, m, p, prepared=prep)
                mapp, _ = evaluate.map_to_estimate(pts, rp.points, est["s"], {"k": est["kappa"]}, est["valid"])
                reps[(m, p)][k] = mapp["k"]
    rows = []
    for m in PARAMS:
        a15, pk15 = amppeaks(base[m][1.5])
        for p in PARAMS[m]:
            a, pk = amppeaks(base[m][p])
            R = reps[(m, p)]
            sd = np.nanstd(R, axis=0, ddof=1) if np.isfinite(R).any() else np.full(N, np.nan)
            u = Z * float(np.nanmedian(sd)) if np.isfinite(sd).any() else np.nan
            rows.append(dict(patient=name, method=m, param=p, U=u,
                             amp_abs=a, amp_ret=a / a15 if a15 and a15 > 0 else np.nan,
                             peaks=pk, peak_ret=pk / pk15 if pk15 and pk15 > 0 else np.nan,
                             n_rep=int(np.isfinite(R).any(axis=1).sum()),
                             valid_frac=float(np.isfinite(base[m][p]).mean())))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from multiprocessing import Pool
    dirs = sorted(DATA.glob("patient*"))
    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, dirs, chunksize=1), 1):
            if r:
                rows.extend(r)
            if k % 10 == 0:
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values(["patient", "method", "param"])
    df.to_csv(OUT / "curves.csv", index=False)
    g = df.groupby(["method", "param"]).agg(U=("U", "median"), amp_abs=("amp_abs", "median"),
                                            amp_ret=("amp_ret", "median"), peaks=("peaks", "median"),
                                            peak_ret=("peak_ret", "median"),
                                            valid_frac=("valid_frac", "median")).reset_index()
    txt = ["== median U / amp / peaks by method,param (100 patients) ==", g.round(4).to_string(index=False)]
    (OUT / "summary.txt").write_text("\n".join(txt), encoding="utf-8")
    # 与 methods_acdc 12 例相同参数下的中位 U 对照
    print("\n".join(txt))
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "cross-method 100 patients M1 vs M3",
         "K": K, "xi": list(XI_LIB), "rms": RMS_INNER, "params": PARAMS,
         "Z": Z, "prom": PROM, "seed_rule": "patient_idx + 7727; xi = XI_LIB[k % 3]"},
        indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
