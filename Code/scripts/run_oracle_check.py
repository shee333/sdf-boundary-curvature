#!/usr/bin/env python3
"""补算逐点理想上界（oracle），并核对与 E1 存档结果一致。

论文 3.7 节引用了"逐点理想上界相对最优固定带宽的增益 26%-38%"，
但先前只在交互中算过，没有留下输出。本脚本按 E1 的同一配置重跑 6 个代表
观测，逐锚点取各带宽下的最小绝对误差，与最优固定带宽比较，结果存入
runs/oracle_<stamp>/oracle.csv。

同时打印与 E1 存档 MAE 的比对，确认重跑逐位一致。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import Grid, experiment, shapes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "runs" / "E1_20261216_054557" / "cases.csv"
OUT = ROOT / "runs" / f"oracle_{time.strftime('%Y%m%d_%H%M%S')}"

SHAPES = {
    "circle20": lambda: shapes.Circle(20.0, center=(40.0, 40.0)),
    "ellipse30x18": lambda: shapes.Ellipse(30.0, 18.0, angle=0.0, center=(40.0, 40.0)),
    "flower4": lambda: shapes.Flower(20.0, 0.06, 4, center=(40.0, 40.0)),
}
SIGMAS = (0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def run_one(shape_name: str, lam: float, A=0.5, h=1.0, phase=(0.0, 0.0), psi=0.0):
    clean = SHAPES[shape_name]()
    L = clean.perimeter()
    m = max(1, int(round(L / lam)))
    lam_eff = L / m
    grid = Grid(int(np.ceil(80.0 / h)), int(np.ceil(80.0 / h)), (h, h),
                origin=(phase[0] * h, phase[1] * h))
    clean_mask = clean.rasterize(grid)
    eta = shapes.integer_cycle_eta(A, m, phase=psi)
    case_id = f"{shape_name}|A{A}|lam{lam}|h{h}|p{phase[0]}_{phase[1]}|psi{psi:.2f}"
    case, aux = experiment.build_case(
        clean, eta, grid, sigmas=list(SIGMAS), case_id=case_id,
        meta={"shape": shape_name, "A": A, "lambda_target": lam,
              "lambda_eff": lam_eff, "m": m, "h": h,
              "phase_x": phase[0], "phase_y": phase[1], "psi": psi},
    )
    mm = experiment.mask_metrics(clean_mask, aux["mask"], grid)
    errs, rows = [], []
    for j, sg in enumerate(case.sigma_mm):
        err, out = experiment.evaluate_case(case, aux, j)
        e = np.abs(out["kappa"] - case.ref_kappa)
        e = np.where(out["valid"], e, np.nan)
        errs.append(e)
        rows.append(dict(case_id=case_id, shape=shape_name, A=A, lam_target=lam,
                         lam_eff=lam_eff, h=h, sigma=float(sg), mae=err["mae"],
                         n_valid=err["n_valid"], **mm))
    E = np.vstack(errs)                     # (J, N)
    common = np.all(np.isfinite(E), axis=0)
    fixed = np.nanmean(np.where(np.isfinite(E), E, np.nan), axis=1)
    jbest = int(np.nanargmin(fixed))
    oracle = np.nanmean(np.nanmin(np.where(common[None, :], E, np.nan), axis=0))
    fixed_common = np.nanmean(E[jbest, common])
    return rows, dict(case_id=case_id, best_sigma=float(SIGMAS[jbest]),
                      fixed_mae=float(fixed_common), oracle_mae=float(oracle),
                      gain=float(1 - oracle / fixed_common), n_common=int(common.sum()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, summ = [], []
    for sh in SHAPES:
        for lam in (8.0, 16.0):
            rows, s = run_one(sh, lam)
            all_rows.extend(rows)
            summ.append(s)
            print(s, flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "cases.csv", index=False)
    sd = pd.DataFrame(summ)
    sd.to_csv(OUT / "oracle.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "oracle_check", "stamp": OUT.name.split("_", 1)[1],
         "sigmas": list(SIGMAS), "n_configs": len(summ),
         "definition": "oracle=mean_a min_s |e(a,s)| on anchors valid at all s; "
                       "fixed=min_s mean_a |e(a,s)| on the same anchors"},
        indent=1), encoding="utf-8")

    print("\n增益：中位 %.3f，范围 %.3f-%.3f"
          % (sd.gain.median(), sd.gain.min(), sd.gain.max()))

    # 与 E1 存档逐格比对
    if E1.exists():
        ref = pd.read_csv(E1)
        m = df.merge(ref[["case_id", "sigma", "mae"]], on=["case_id", "sigma"],
                     suffixes=("", "_e1"))
        d = np.abs(m.mae - m.mae_e1)
        print(f"与 E1 存档比对：{len(m)} 格，最大绝对差 {d.max():.3e}")
    print("->", OUT)


if __name__ == "__main__":
    main()
