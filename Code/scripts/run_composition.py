#!/usr/bin/env python3
"""副本数与组成的拆分：同 ξ 的 8 对 24 份，以及同 K 的混合对单层。

第二轮的表 6 显示混合带宽比任一单层高 0.34 至 0.45 mm，而 20 例检查显示
8 份比 24 份低约 0.34 mm；两者量级相同，无法据此归因。本脚本在前 20 例上
为每种 ξ 各生成 24 份新种子副本（共 72 份/例），从而：

  1. K_effect：同一 ξ 内，24 份 减 取自其中的前 8 份；
  2. composition：同为 24 份时，混合（每层 8 份）减 单层 24 份。

副本同时映射到该患者固定的一组参考锚点；仅在双方均达标时计算差值。

输出：runs/composition_<stamp>/{bands.csv, paired.csv, summary.txt}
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
from sdfgeo import evaluate, geometry, io_cmr, perturbation, sdf  # noqa: E402
from run_scale_map import RMS_INNER, SIGMAS, XI_LIB, Z  # noqa: E402
from run_scale_map_strat import cont_bandwidth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"composition_{time.strftime('%Y%m%d_%H%M%S')}"
N_PATIENTS = 12
K_PER_XI = 24


def band_from_sd(sd, eps=0.01):
    med = np.nanmedian(sd, axis=0)
    ok = np.isfinite(med) & (med > 0)
    if ok.sum() < 3:
        return np.nan
    f = PchipInterpolator(np.log(np.asarray(SIGMAS)[ok]), np.log(med[ok]),
                          extrapolate=False)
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
    main = sdf.main_ring(sdf.extract_rings(mask, grid))
    pts, _, _ = sdf.anchors(main, 0.5)
    N, J = len(pts), len(SIGMAS)

    draws = {}
    seed = int(name[7:]) + 606061
    for xi in XI_LIB:
        rng = np.random.default_rng(seed + int(xi * 100))
        arr = np.full((K_PER_XI, N, J), np.nan)
        for k in range(K_PER_XI):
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
        draws[xi] = arr

    rows = []
    for xi in XI_LIB:
        a = draws[xi]
        rows.append(dict(patient=name, label=f"xi{xi:g}_K8",
                         sigma=band_from_sd(np.nanstd(a[:8], axis=0))))
        rows.append(dict(patient=name, label=f"xi{xi:g}_K24",
                         sigma=band_from_sd(np.nanstd(a, axis=0))))
    mix = np.concatenate([draws[xi][:8] for xi in XI_LIB], axis=0)
    rows.append(dict(patient=name, label="mix_K24",
                     sigma=band_from_sd(np.nanstd(mix, axis=0))))
    return rows


def main():
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))[:N_PATIENTS]
    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, dirs, chunksize=1), 1):
            if r:
                rows.extend(r)
            print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bands.csv", index=False)

    wide = df.pivot(index="patient", columns="label", values="sigma")
    pairs = []
    for a, b, kind in [
        ("xi1.5_K8", "xi1.5_K24", "K_effect"),
        ("xi3_K8", "xi3_K24", "K_effect"),
        ("xi6_K8", "xi6_K24", "K_effect"),
        ("mix_K24", "xi1.5_K24", "composition"),
        ("mix_K24", "xi3_K24", "composition"),
        ("mix_K24", "xi6_K24", "composition"),
    ]:
        ok = np.isfinite(wide[a]) & np.isfinite(wide[b])
        d = (wide[b] - wide[a])[ok]
        pairs.append(dict(comparison=kind, a=a, b=b, n=int(ok.sum()),
                          median=float(d.median()),
                          q25=float(d.quantile(.25)), q75=float(d.quantile(.75))))
    pr = pd.DataFrame(pairs)
    pr.to_csv(OUT / "paired.csv", index=False)
    print(pr.round(3).to_string(index=False))
    lines = ["n=%d patients, K=%d per xi" % (wide.shape[0], K_PER_XI), "",
             pr.round(3).to_string(index=False)]
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "composition_vs_K", "n_patients": N_PATIENTS,
         "k_per_xi": K_PER_XI, "xi": list(XI_LIB), "rms": RMS_INNER,
         "definition": "patient median anchor SD -> PCHIP root at 1.96 SD = 0.01"},
        indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
