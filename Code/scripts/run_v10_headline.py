#!/usr/bin/env python3
"""v10 主结果：统一样本标准差定义（ddof=1）下的稳定带宽与自身带宽保留率。

输入：grid_final 的 stage1 缓存（每例 24 份合成副本的掩膜与 5 个 Otsu 设置掩膜）
输出：runs/v10_headline_<stamp>/{patients.csv, summary.txt}
对每条分析线：U(σ)=1.96×中位锚点 SD（ddof=1），PCHIP 连续根得 σ_stab(ε)；
在该 σ_stab 处直接估计原掩膜曲率，得幅度比与峰数比（相对 1.5 mm）。
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import evaluate, geometry, io_cmr, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"v10_headline_{time.strftime('%Y%m%d_%H%M%S')}"
CACHE = ROOT / "runs" / "grid_final_cache" / "stage1.pkl"
SIG = np.array([1.5, 2.0, 3.0, 4.0, 6.0, 8.0])
EPS = (0.005, 0.01, 0.02, 0.04)
Z = 1.959964
PROM = 0.01


def amp_pk(k):
    ok = np.isfinite(k)
    kk = np.where(ok, k, 0.0)
    a = float(np.nanpercentile(k, 95) - np.nanpercentile(k, 5))
    pk, _ = find_peaks(kk, prominence=PROM)
    return a, int(len(pk))


def root_band(u, eps):
    ok = np.isfinite(u) & (u > 0)
    if ok.sum() < 3:
        return np.nan
    f = PchipInterpolator(np.log(SIG[ok]), np.log(u[ok]), extrapolate=False)
    g = np.exp(np.linspace(np.log(SIG[ok][0]), np.log(SIG[ok][-1]), 2000))
    v = np.exp(f(np.log(g)))
    m = v <= eps  # u 已是 U = 1.96×SD
    if not m.any():
        return np.inf
    s = float(g[np.argmax(m)])
    if s < 1.51:
        return 1.5
    return s


def worker(args):
    nm, r = args
    img, mask, grid, _ = io_cmr.load_acdc(DATA / nm, "ED")
    ring0 = r["ring0"]; pts = r["pts"]
    F0 = r["F0"]
    out = []
    for ds in ("synthetic", "observer"):
        if ds == "observer" and (r["obs_ok"] < 2 or not np.all(np.isfinite(r["U_obs"]))):
            out.append(dict(patient=nm, dataset=ds, ok=False))
            continue
        mlist = r["mask_list"] if ds == "synthetic" else r["obs_list"]
        U = np.zeros(len(SIG))
        for j, sg in enumerate(SIG):
            K = np.full((len(mlist), len(pts)), np.nan)
            for i, mp in enumerate(mlist):
                try:
                    rp = sdf.main_ring(sdf.extract_rings(mp, grid))
                except Exception:  # noqa: BLE001
                    continue
                Fp = sdf.signed_edt(mp, grid)
                pp, nn, sp = sdf.anchors(rp, 0.5)
                b = geometry.estimate_curve(Fp, grid, pp, nn, float(sg))
                mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp, {"k": b["kappa"]}, b["valid"])
                K[i] = mapp["k"]
            U[j] = Z * float(np.nanmedian(np.nanstd(K, axis=0, ddof=1)))
        amp15, pk15 = amp_pk(r["base_grid"][1.5])
        rec = dict(patient=nm, dataset=ds, ok=True, amp15=amp15, pk15=pk15)
        for j, sg in enumerate(SIG):
            a, pk = amp_pk(r["base_grid"][sg])
            rec[f"U_{sg:g}"] = U[j]
            rec[f"R_{sg:g}"] = a / amp15 if amp15 > 0 else np.nan
            rec[f"Rpk_{sg:g}"] = pk / pk15 if pk15 > 0 else np.nan
        for e in EPS:
            s = root_band(U, e)
            rec[f"stab_{e:g}"] = s
            if np.isfinite(s):
                pp, nn, sp = sdf.anchors(ring0, 0.5)
                b = geometry.estimate_curve(F0, grid, pp, nn, float(s))
                a, pk = amp_pk(np.where(b["valid"], b["kappa"], np.nan))
                rec[f"amp_ret_self_{e:g}"] = a / amp15 if amp15 > 0 else np.nan
                rec[f"pk_ret_self_{e:g}"] = pk / pk15 if pk15 > 0 else np.nan
                rec[f"peaks_self_{e:g}"] = pk
            else:
                rec[f"amp_ret_self_{e:g}"] = np.nan
                rec[f"pk_ret_self_{e:g}"] = np.nan
                rec[f"peaks_self_{e:g}"] = 0
        out.append(rec)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "rb") as fh:
        res = pickle.load(fh)
    from multiprocessing import Pool
    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for k, rr in enumerate(pool.imap_unordered(worker, list(res.items())), 1):
            rows.extend(rr)
            if k % 10 == 0:
                print(f"[{k}/{len(res)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "patients.csv", index=False)
    lines = ["v10 主结果（ddof=1）"]
    for ds in ("synthetic", "observer"):
        g = df[(df.dataset == ds) & (df.ok == True)]  # noqa: E712
        lines.append(f"== {ds}: n_total={len(df[df.dataset==ds])}, evaluable={len(g)}")
        for e in EPS:
            v = g[f"stab_{e:g}"].astype(float)
            fin = v[np.isfinite(v)]; inf = np.isinf(v).sum()
            lines.append(f" eps={e:g}: median {fin.median():.3f} IQR {fin.quantile(.25):.3f}-{fin.quantile(.75):.3f}"
                         f" reached {len(fin)} unreached {inf} n={len(g)}")
        g01 = g[np.isfinite(g["stab_0.01"].astype(float))]
        lines.append(f" eps=0.01 self-band amp_ret {g01['amp_ret_self_0.01'].median():.4f} "
                     f"[{g01['amp_ret_self_0.01'].quantile(.25):.4f},{g01['amp_ret_self_0.01'].quantile(.75):.4f}], "
                     f"peak_ret {g01['pk_ret_self_0.01'].median():.4f} "
                     f"[{g01['pk_ret_self_0.01'].quantile(.25):.4f},{g01['pk_ret_self_0.01'].quantile(.75):.4f}]")
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print("->", OUT)


if __name__ == "__main__":
    main()
