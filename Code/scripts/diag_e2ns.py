#!/usr/bin/env python3
"""诊断：非平稳正对照中逐点选择为何未取得 oracle 收益。

复现 circle20_lam16 一个案例，输出：
  - V(s,σ) 在粗糙半圈与平滑半圈的中位数（检验方差估计是否分辨出空间差异）
  - 逐锚点 oracle 最优 σ 与 M7 选择的 σ 的分布及相关
  - 选择的 σ 沿弧长的取值个数（检验是否被平滑约束压成单一尺度）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_e2_nonstationary as ns  # noqa: E402
from sdfgeo import evaluate, experiment, geometry, select, sdf  # noqa: E402
from sdfgeo.grid import Grid  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "runs" / "E2ns_diag_20261216"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sname, lam, seed = "circle20", 16.0, 1
    clean = ns.SHAPES[sname]()
    L = clean.perimeter()
    grid = Grid(80, 80, (1.0, 1.0))
    rng_out = np.random.default_rng(1000 + seed)
    s_nodes = np.arange(0, L, 0.25)
    vals = ns.ns_eta(s_nodes, ns.RMS, rng_out)
    from scipy.interpolate import CubicSpline
    spl = CubicSpline(np.r_[s_nodes, L], np.r_[vals, vals[0]], bc_type="periodic")
    case, aux = experiment.build_case(clean, lambda s, Lm: spl(np.mod(s, Lm)), grid,
                                      sigmas=ns.SIGMAS, case_id=f"{sname}_lam{lam}_ns")
    F = sdf.signed_edt(aux["mask"], grid)
    ring = aux["ring"]
    pts, nrm, s_anchor = sdf.anchors(ring, 0.5)
    N, J = len(pts), len(ns.SIGMAS)
    K = np.full((N, J), np.nan)
    valid = np.zeros((N, J), bool)
    for j, sg in enumerate(ns.SIGMAS):
        r = geometry.estimate_curve(F, grid, pts, nrm, sg)
        K[:, j], valid[:, j] = r["kappa"], r["valid"]

    rng = np.random.default_rng(2000 + seed)
    reps = np.zeros((ns.N_REPLICA, N, J))
    ok = np.zeros((ns.N_REPLICA, N, J), bool)
    for k in range(ns.N_REPLICA):
        mp, _ = ns.ns_mask(ring.points, ring.normal, grid, rng)
        Fp = sdf.signed_edt(mp, grid)
        rp = sdf.main_ring(sdf.extract_rings(mp, grid))
        pp, nn, sp = sdf.anchors(rp, 0.5)
        for j, sg in enumerate(ns.SIGMAS):
            b = geometry.estimate_curve(Fp, grid, pp, nn, sg)
            mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp, {"k": b["kappa"]}, b["valid"])
            reps[k, :, j], ok[k, :, j] = mapp["k"], mapp["valid"]
    V = np.nanvar(np.where(ok, reps, np.nan), axis=0)
    B, _ = select.bias_from_difference_quotients(K, np.asarray(ns.SIGMAS) ** 2 / 2,
                                                 valid & np.isfinite(K))
    D = (np.asarray(ns.SIGMAS) ** 2 / 2)[None, :] * B[:, None]

    rows = []
    rough = (s_anchor < L / 4) | (s_anchor > 3 * L / 4)
    for j, sg in enumerate(ns.SIGMAS):
        rows.append(dict(sigma=sg,
                         v_rough=float(np.nanmedian(V[rough, j])),
                         v_smooth=float(np.nanmedian(V[~rough, j])),
                         d_rough=float(np.nanmedian(np.abs(D[rough, j]))),
                         d_smooth=float(np.nanmedian(np.abs(D[~rough, j])))))
    pd.DataFrame(rows).to_csv(OUT / "variance_contrast.csv", index=False)
    print(pd.DataFrame(rows).round(6).to_string(index=False))

    # 逐锚点 oracle
    E = []
    for j in range(J):
        _, out = experiment.evaluate_case(case, aux, j)
        E.append(np.abs(out["kappa"] - case.ref_kappa))
    E = np.vstack(E)
    common = np.all(np.isfinite(E), axis=0)
    oracle_idx = np.argmin(np.where(common[None, :], E, np.nan), axis=0)
    oracle = float(np.nanmean(np.nanmin(np.where(common[None, :], E, np.nan), axis=0)))

    R, _ = select.local_risk(D, V, 1.0, ns.U0)
    sol = select.solve_cycle(R, np.asarray(ns.SIGMAS), gamma=0.05, r0=ns.R0,
                             valid=valid & np.isfinite(R))
    sel = sol["indices"]

    # 实际偏差与差分商偏差估计的对比（共同支撑）
    from scipy.spatial import cKDTree
    near = cKDTree(np.asarray(aux["ref_pts"])).query(pts)[1]
    comp = []
    for j, sg in enumerate(ns.SIGMAS):
        m = np.isfinite(K[:, j]) & valid[:, j]
        comp.append(dict(sigma=sg,
                         actual_bias=float(np.nanmedian(np.abs(K[m, j] - case.ref_kappa[near][m]))),
                         est_bias=float(np.nanmedian(np.abs(D[m, j]))),
                         sd_rep=float(np.sqrt(np.nanmedian(V[m, j])))))
    pd.DataFrame(comp).to_csv(OUT / "bias_compare.csv", index=False)
    print(pd.DataFrame(comp).round(5).to_string(index=False))

    # oracle 的最优 σ 沿弧长的分布：粗糙半圈是否更小
    sel_map, _ = evaluate.map_to_estimate(aux["ref_pts"], ring.points, s_anchor,
                                          {"idx": np.clip(sel, 0, J - 1).astype(float)},
                                          np.ones(N, bool))
    s_ref = np.asarray(case.ref_s, float)
    out = pd.DataFrame(dict(s=s_ref, oracle_sigma=np.asarray(ns.SIGMAS)[oracle_idx],
                            selected_sigma=np.asarray(ns.SIGMAS)[
                                np.clip(np.rint(sel_map["idx"]).astype(int), 0, J - 1)],
                            rough=(s_ref < L / 4) | (s_ref > 3 * L / 4), oracle_ok=common))
    out.to_csv(OUT / "anchors.csv", index=False)
    print("\noracle best sigma: rough median %.2f, smooth median %.2f"
          % (out[out.rough].oracle_sigma.median(), out[~out.rough].oracle_sigma.median()))
    print("selected sigma distinct values:", np.unique(out.selected_sigma).tolist())
    print("selected vs oracle agreement: %.1f%%"
          % (100 * np.mean(out.selected_sigma == out.oracle_sigma)))
    print("M7 picks smaller sigma in rough half: %.2f vs %.2f"
          % (out[out.rough].selected_sigma.median(), out[~out.rough].selected_sigma.median()))
    print("oracle sigma distinct values:", np.unique(out.oracle_sigma).tolist())

    # Lepski 规则：从粗到细，取与所有更细带宽一致的最大带宽
    print("\nLepski:")
    ref_k = case.ref_kappa
    for Gam in (1.0, 1.5, 2.0, 3.0):
        idx_l = np.zeros(N, int)
        for i in range(N):
            best = 0
            for j in range(J):
                dif = np.abs(K[i, j] - K[i, :j])
                sd = np.sqrt(V[i, :j] + V[i, j])
                if np.all(dif <= Gam * sd):
                    best = j
            idx_l[i] = best
        m, _ = evaluate.map_to_estimate(aux["ref_pts"], ring.points, s_anchor,
                                        {"k": K[np.arange(N), idx_l]},
                                        valid[np.arange(N), idx_l])
        e = evaluate.paired_errors(m["k"], ref_k, m["valid"])
        print(f"  Gamma={Gam}: MAE {e['mae']:.4f} (oracle {oracle:.4f}), "
              f"sig rough {np.median(np.asarray(ns.SIGMAS)[idx_l][rough]):.1f} "
              f"smooth {np.median(np.asarray(ns.SIGMAS)[idx_l][~rough]):.1f}")


if __name__ == "__main__":
    main()
