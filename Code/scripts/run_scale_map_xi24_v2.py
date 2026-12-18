#!/usr/bin/env python3
"""等副本数分层（v2）：逐实现保存曲率场后按统一定义计算样本 SD。

在 run_scale_map_xi24 相同种子规则下重新生成三种 ξ 各 24 份副本（每例 72 份），
把每份副本映射到参考锚点的曲率场保留在内存中，按以下口径计算（ddof=1）：
  single_xi  ：某一层 24 份实现的逐锚点样本 SD
  mix24      ：每层取前 8 份，合并 24 份实现（8+8+8）的逐锚点样本 SD
  all72      ：72 份实现的逐锚点样本 SD（作为参考）
对每种 SD 曲线按与主分析相同的定义求 0.005/0.01/0.02/0.04 的连续稳定带宽。

输出：runs/scale_map_xi24v2_<stamp>/{patients.csv, summary.txt, summary_xi.csv}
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
OUT = ROOT / "runs" / f"scalemap_xi24v2_{time.strftime('%Y%m%d_%H%M%S')}"
K = 24
EPS_LIST = (0.005, 0.01, 0.02, 0.04)


def run_one(pdir: Path):
    name = pdir.name
    img, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    main = sdf.main_ring(sdf.extract_rings(mask, grid))
    pts, _, _ = sdf.anchors(main, 0.5)
    N, J = len(pts), len(SIGMAS)
    arr = {}
    for xi in XI_LIB:
        rng = np.random.default_rng(int(name[7:]) + int(xi * 1000) + 424242)
        A = np.full((K, N, J), np.nan)
        for k in range(K):
            mp, _, _, _, _ = perturbation.perturb_mask(main.points, main.normal, grid,
                                                       RMS_INNER, xi, rng)
            try:
                rp = sdf.main_ring(sdf.extract_rings(mp, grid))
            except Exception:  # noqa: BLE001
                continue
            Fp = sdf.signed_edt(mp, grid)
            pp, nn, sp = sdf.anchors(rp, 0.5)
            for j, sg in enumerate(SIGMAS):
                b = geometry.estimate_curve(Fp, grid, pp, nn, sg)
                mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp, {"k": b["kappa"]}, b["valid"])
                A[k, :, j] = mapp["k"]
        arr[xi] = A
    # 统计口径
    out_sd = {}
    for xi in XI_LIB:
        out_sd[f"xi{xi:g}"] = np.nanstd(arr[xi], axis=0, ddof=1)
    mix = np.concatenate([arr[xi][:8] for xi in XI_LIB], axis=0)   # 24 份混合
    all72 = np.concatenate([arr[xi] for xi in XI_LIB], axis=0)
    out_sd["mix24"] = np.nanstd(mix, axis=0, ddof=1)
    out_sd["all72"] = np.nanstd(all72, axis=0, ddof=1)
    # 旧的 sqrt(mean(var)) 口径（对照）
    out_sd["mix_sqrtmean"] = np.sqrt(np.mean([out_sd[f"xi{xi:g}"] ** 2 for xi in XI_LIB], axis=0))
    row = dict(patient=name, spacing_mm=float(grid.hx), n_anchor=N)
    for tag, sd in out_sd.items():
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
    for tag in ["mix24", "all72", "mix_sqrtmean", "xi1.5", "xi3", "xi6"]:
        for eps in EPS_LIST:
            v = pat[f"cont_{tag}_{eps:g}"].astype(float)
            fin = v[np.isfinite(v)]
            bs = [np.median(rng.choice(fin.values, len(fin))) for _ in range(5000)] if len(fin) else [np.nan]
            out.append(dict(stratum=tag, eps=eps, n=len(v), unreached=int(np.isinf(v).sum()),
                            median=float(fin.median()) if len(fin) else np.nan,
                            q25=float(fin.quantile(.25)) if len(fin) else np.nan,
                            q75=float(fin.quantile(.75)) if len(fin) else np.nan,
                            ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5))))
    s = pd.DataFrame(out)
    s.to_csv(OUT / "summary_xi.csv", index=False)
    txt = s.round(3).to_string(index=False)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "equal-K strata v2, ddof=1, pooled mixed sample SD",
         "k_per_xi": K, "xi": list(XI_LIB), "rms": RMS_INNER, "sigmas": list(SIGMAS),
         "z": Z, "mix24": "first 8 replicas of each stratum concatenated (24 total)",
         "all72": "all 72 replicas concatenated"}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
