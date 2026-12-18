#!/usr/bin/env python3
"""E1 双真值（共同支撑）：同一观测在两个真值与全部候选带宽上的锚点交集。

第二轮按"逐带宽"取两真值的共同有效锚点；第三轮指出选尺比较应在同一批
锚点上进行。本脚本对每个观测先取全部候选带宽、两个真值都有效的锚点交集，
再在该固定支撑上计算两种 MAE，并导出审计工具要求的 e1.csv。

输出：runs/E1common_<stamp>/{cases.csv, e1.csv, anchors.csv, summary.txt}
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdfgeo import Grid, experiment, shapes  # noqa: E402
from run_e1_two_truths import SHAPES, AMPLITUDES, LAMBDAS, SPACINGS, PHASES, PSI, \
    clean_curvature, sigmas_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / f"E1common_{time.strftime('%Y%m%d_%H%M%S')}"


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
    ids = np.sort(np.where(common)[0].astype("<i8"))
    fp = hashlib.sha256(ids.tobytes()).hexdigest()[:16]
    rows = []
    for j, sg in enumerate(case.sigma_mm):
        e_eta = K[j, common] - ref[common]
        e_0 = K[j, common] - k0[common]
        rows.append({"observation": case.case_id, "config": case.case_id.rsplit("|", 1)[0],
                     "wave": float(lam), "sigma": float(sg),
                     "eta": float(np.mean(np.abs(e_eta))),
                     "original": float(np.mean(np.abs(e_0))),
                     "n_valid": int(common.sum()), "n_total": int(len(common)),
                     "anchor_hash": fp})
    return rows, dict(observation=case.case_id, n_common=int(common.sum()),
                      n_total=int(len(common)))


def main():
    import pandas as pd
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    cfg = [(s, A, lam, h, ph, psi)
           for s in SHAPES for A in AMPLITUDES for lam in LAMBDAS
           for h in SPACINGS for ph in PHASES for psi in PSI]
    print(f"configs: {len(cfg)}", flush=True)
    t0 = time.time()
    rows, anch = [], []
    with Pool(3) as pool:
        for k, (r, a) in enumerate(pool.imap_unordered(run_one, cfg, chunksize=4), 1):
            rows.extend(r)
            anch.append(a)
            if k % 100 == 0:
                print(f"[{k}/{len(cfg)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cases.csv", index=False)
    pd.DataFrame(anch).to_csv(OUT / "anchors.csv", index=False)

    e1 = pd.read_csv(ROOT / "runs" / "E1_20261216_054557" / "cases.csv")
    qual = e1[["case_id", "dice", "hd95"]].drop_duplicates("case_id")
    qual = qual.rename(columns={"case_id": "observation"})
    exp = df.merge(qual, on="observation", how="left")
    exp[["config", "wave", "sigma", "dice", "hd95", "eta", "original",
         "n_valid", "n_total", "anchor_hash"]].to_csv(OUT / "e1.csv", index=False)

    txt = [f"observations {df.observation.nunique()}, rows {len(df)}",
           f"common anchors: median {np.median([a['n_common'] for a in anch]):.0f}, "
           f"min {min(a['n_common'] for a in anch)}, "
           f"fraction of total median "
           f"{np.median([a['n_common']/a['n_total'] for a in anch]):.3f}"]
    lines = "\n".join(txt)
    (OUT / "summary.txt").write_text(lines, encoding="utf-8")
    print(lines)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "E1 common support across bands and truths",
         "definition": "intersection of valid anchors across both truths and all candidate bands",
         "n_configs": len(cfg)}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
