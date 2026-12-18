#!/usr/bin/env python3
"""E1 双真值共同支撑：逐锚点存档、有效率分层与三行主表。

复算 E1common（同一观测在两个真值、全部候选带宽上共同有效的锚点交集），
并落盘逐锚点数值，用于：
  1. 按波长、像素间距、曲率分位报告共同支撑的有效率；
  2. 主表三行（固定 1.5 mm、按 Γη 选尺、按 Γ0 选尺）在同一批锚点上
     计算，按配置整块自助并用同一批抽样比较两列；
  3. 另算只要求 1.5 mm 处两种真值共同有效（即 1.5 mm 有效锚点）的结果。

输出：runs/E1anchors_<stamp>/{anchors.parquet, cases.csv, summary.txt}
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdfgeo import Grid, evaluate, experiment, shapes  # noqa: E402
from run_e1_two_truths import SHAPES, AMPLITUDES, LAMBDAS, SPACINGS, PHASES, PSI, \
    clean_curvature, sigmas_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / f"E1anchors_{time.strftime('%Y%m%d_%H%M%S')}"


def run_one(args):
    sname, A, lam, h, (px, py), psi = args
    clean = SHAPES[sname]()
    L = clean.perimeter()
    m = max(1, int(round(L / lam)))
    grid = Grid(int(np.ceil(80.0 / h)), int(np.ceil(80.0 / h)), (h, h),
                origin=(px * h, py * h))
    eta = shapes.integer_cycle_eta(A, m, phase=psi)
    case, aux = experiment.build_case(
        clean, eta, grid, sigmas=sigmas_for(h),
        case_id=f"{sname}|A{A}|lam{lam}|h{h}|p{px}_{py}|psi{psi:.2f}",
        meta={"shape": sname, "A": A, "lambda_target": lam, "lambda_eff": L / m,
              "m": m, "h": h, "phase_x": px, "phase_y": py, "psi": psi})
    ref_pts = np.asarray(aux["ref_pts"], float)
    k0 = clean_curvature(clean, ref_pts)
    ref = np.asarray(case.ref_kappa, float)
    outs = [experiment.evaluate_case(case, aux, j)[1] for j in range(len(case.sigma_mm))]
    K = np.vstack([o["kappa"] for o in outs])
    valid = np.vstack([np.asarray(o["valid"], bool) for o in outs])
    valid &= np.isfinite(K) & np.isfinite(ref)[None, :] & np.isfinite(k0)[None, :]
    common = np.all(valid, axis=0)
    j15 = int(np.argmin(np.abs(case.sigma_mm - 1.5)))
    assert abs(case.sigma_mm[j15] - 1.5) < 1e-9
    v15 = valid[j15].copy()
    ids = np.sort(np.where(common)[0].astype("<i8"))
    fp = hashlib.sha256(ids.tobytes()).hexdigest()[:16]
    s_anchor = np.asarray(aux["ring"].points, float)  # unused
    rows = dict(
        observation=case.case_id,
        s_mm=np.asarray(case.ref_s, float),
        idx=np.arange(len(ref)),
        kappa_eta=ref, kappa0=k0,
        common=common, valid_15=v15,
        kappa_15=np.where(v15, K[j15], np.nan),
        anchor_hash=fp,
        n_anchor_obs=int(len(case.est_s)),
    )
    meta = dict(observation=case.case_id, shape=sname, A=A, wave=float(lam), h=h,
                n_common=int(common.sum()), n_valid15=int(v15.sum()),
                n_total=int(len(common)))
    return rows, meta


def main():
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    cfg = [(s, A, lam, h, ph, psi)
           for s in SHAPES for A in AMPLITUDES for lam in LAMBDAS
           for h in SPACINGS for ph in PHASES for psi in PSI]
    print(f"configs: {len(cfg)}", flush=True)
    t0 = time.time()
    parts, metas = [], []
    with Pool(3) as pool:
        for k, (r, m) in enumerate(pool.imap_unordered(run_one, cfg, chunksize=4), 1):
            parts.append(r)
            metas.append(m)
            if k % 100 == 0:
                print(f"[{k}/{len(cfg)}] {time.time()-t0:.0f}s", flush=True)
    rec = []
    for r in parts:
        n = len(r["idx"])
        df = pd.DataFrame({
            "observation": r["observation"], "anchor": r["idx"], "s_mm": r["s_mm"],
            "kappa_eta": r["kappa_eta"], "kappa0": r["kappa0"],
            "common": r["common"], "valid_15": r["valid_15"], "kappa_15": r["kappa_15"],
        })
        rec.append(df)
    anc = pd.concat(rec, ignore_index=True)
    anc.to_parquet(OUT / "anchors.parquet", index=False)
    meta = pd.DataFrame(metas)
    meta["frac_common"] = meta.n_common / meta.n_total
    meta["frac_15"] = meta.n_valid15 / meta.n_total
    meta.to_csv(OUT / "anchor_summary.csv", index=False)
    print(f"anchors {len(anc)}, obs {len(meta)}; common median {meta.n_common.median():.0f}; "
          f"frac median {meta.frac_common.median():.3f}; 1.5 valid frac {meta.frac_15.median():.3f}")
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "E1 common-support per-anchor archive",
         "definition": "common = valid across both truths and all candidate bands; "
                       "valid_15 = valid at sigma=1.5 mm",
         "n_configs": len(cfg)}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
