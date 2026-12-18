#!/usr/bin/env python3
"""正对照：非平稳扰动下的逐点带宽选择。

E2 的平稳扰动下，逐点选择没有可争取的差异。本脚本把外层真值与内层副本都改为
非平稳过程：沿轮廓一半的相关长度为 1.5 mm，另一半为 6 mm，用余弦权重平滑过渡。
若逐点选择在误差确实随位置变化的场景仍无收益，才能说明该实现的问题不在数据。

输出：runs/E2ns_<stamp>/cases.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import evaluate, experiment, geometry, perturbation, select, sdf, shapes  # noqa: E402
from sdfgeo.grid import Grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / f"E2ns_{time.strftime('%Y%m%d_%H%M%S')}"

SIGMAS = (0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
N_REPLICA = 24
XI_PAIR = (1.5, 6.0)
RMS = 0.5
C_V = (0.25, 1.0, 4.0)
GAMMA = (0.0, 0.05, 0.2)
U0, R0 = 1e-3, 0.01
SHAPES = {
    "circle20": lambda: shapes.Circle(20.0, center=(40.0, 40.0)),
    "ellipse30x18": lambda: shapes.Ellipse(30.0, 18.0, angle=0.0, center=(40.0, 40.0)),
    "flower4": lambda: shapes.Flower(20.0, 0.06, 4, center=(40.0, 40.0)),
}


def ns_eta(s, rms, rng, xi_pair=XI_PAIR):
    """沿弧长非平稳：w(s)=cos²(πs/L) 控制两个相关长度的混合。"""
    s = np.asarray(s, float)
    L = s[-1] + (s[1] - s[0])
    w = 0.5 * (1 + np.cos(2 * np.pi * s / L))
    e1 = perturbation.correlated_field(s, 1.0, xi_pair[0], rng)
    e2 = perturbation.correlated_field(s, 1.0, xi_pair[1], rng)
    e = w * e1 + (1 - w) * e2
    return rms * e / e.std()


def ns_mask(ring_points, ring_normals, grid, rng, ds=0.25):
    p = shapes.resample_closed(ring_points, ds)
    s, L, _ = shapes.arclength_and_tangent(p)
    s = np.arange(len(p)) * (L / len(p))
    nrm = shapes.outward_normals_ccw(p)
    eta = ns_eta(s, RMS, rng)
    q = p + nrm * eta[:, None]
    return perturbation.rasterize_curve(q, grid), eta


def run_case(sname, lam, h=1.0, phase=(0.0, 0.0), seed=0):
    clean = SHAPES[sname]()
    L = clean.perimeter()
    grid = Grid(int(np.ceil(80 / h)), int(np.ceil(80 / h)), (h, h),
                origin=(phase[0] * h, phase[1] * h))
    # 外层真值：同一非平稳过程的一次实现，采样后作周期插值
    rng_out = np.random.default_rng(1000 + seed)
    s_nodes = np.arange(0, L, 0.25)
    vals = ns_eta(s_nodes, RMS, rng_out)
    spl = CubicSpline(np.r_[s_nodes, L], np.r_[vals, vals[0]], bc_type="periodic")

    def eta_callable(s, Lmm):
        return spl(np.mod(s, Lmm))

    case, aux = experiment.build_case(clean, eta_callable, grid, sigmas=SIGMAS,
                                      case_id=f"{sname}_lam{lam}_ns", meta={"lambda_mm": lam})
    F = sdf.signed_edt(aux["mask"], grid)
    ring = aux["ring"]
    pts, nrm, s_anchor = sdf.anchors(ring, 0.5)
    N, J = len(pts), len(SIGMAS)
    K = np.full((N, J), np.nan)
    valid = np.zeros((N, J), bool)
    for j, sg in enumerate(SIGMAS):
        res = geometry.estimate_curve(F, grid, pts, nrm, sg)
        K[:, j] = res["kappa"]
        valid[:, j] = res["valid"]

    rng = np.random.default_rng(2000 + seed)
    reps = np.zeros((N_REPLICA, N, J))
    ok_rep = np.zeros((N_REPLICA, N, J), bool)
    for k in range(N_REPLICA):
        mp, _ = ns_mask(ring.points, ring.normal, grid, rng)
        Fp = sdf.signed_edt(mp, grid)
        rp = sdf.main_ring(sdf.extract_rings(mp, grid))
        pp, nn, sp = sdf.anchors(rp, 0.5)
        for j, sg in enumerate(SIGMAS):
            b = geometry.estimate_curve(Fp, grid, pp, nn, sg)
            mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp, {"k": b["kappa"]}, b["valid"])
            reps[k, :, j] = mapp["k"]
            ok_rep[k, :, j] = mapp["valid"]
    V = np.nanvar(np.where(ok_rep, reps, np.nan), axis=0)

    B, _ = select.bias_from_difference_quotients(K, np.asarray(SIGMAS) ** 2 / 2, valid & np.isfinite(K))
    D = (np.asarray(SIGMAS) ** 2 / 2)[None, :] * B[:, None]

    rows = []
    for j, sg in enumerate(SIGMAS):
        err, _ = experiment.evaluate_case(case, aux, j)
        rows.append(dict(case=case.case_id, method="M6", sigma=sg, c_v=np.nan, gamma=np.nan,
                         **{k: err[k] for k in ("mae", "rmse", "valid_frac", "n_valid")}))
    for c_v in C_V:
        R, u = select.local_risk(D, V, c_v, U0)
        for gamma in GAMMA:
            sol = select.solve_cycle(R, np.asarray(SIGMAS), gamma=gamma, r0=R0,
                                     valid=valid & np.isfinite(R))
            idx = sol["indices"]
            ks = np.where(sol["fallback"], np.nan,
                          K[np.arange(N), np.clip(idx, 0, J - 1)])
            out, _ = evaluate.map_to_estimate(aux["ref_pts"], ring.points, s_anchor,
                                              {"kappa": ks}, np.isfinite(ks))
            err = evaluate.paired_errors(out["kappa"], case.ref_kappa, out["valid"])
            rows.append(dict(case=case.case_id, method="M7", sigma=np.nan, c_v=c_v, gamma=gamma,
                             **{k: err[k] for k in ("mae", "rmse", "valid_frac", "n_valid")}))
    # 逐锚点 Oracle
    errs = []
    for j in range(J):
        err, out = experiment.evaluate_case(case, aux, j)
        errs.append(np.abs(out["kappa"] - case.ref_kappa))
    E = np.vstack(errs)
    common = np.all(np.isfinite(E), axis=0)
    oracle = np.nanmean(np.nanmin(np.where(common[None, :], E, np.nan), axis=0))
    rows.append(dict(case=case.case_id, method="oracle", sigma=np.nan, c_v=np.nan, gamma=np.nan,
                     mae=float(oracle), rmse=np.nan, valid_frac=float(common.mean()),
                     n_valid=int(common.sum())))
    return rows


def main():
    import pandas as pd

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    seed = 0
    for sname in SHAPES:
        for lam in (8.0, 16.0):
            rows.extend(run_case(sname, lam, seed=seed))
            seed += 1
            print(sname, lam, f"{time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cases.csv", index=False)
    piv = df.pivot_table(index="case", columns="method", values="mae", aggfunc="mean")
    print(piv.round(4).to_string())
    print("\nM7 best:", round(df[df.method == "M7"].mae.min(), 4))
    print("\nM6 best fixed mean:", round(df[df.method == "M6"].groupby("case").mae.min().mean(), 4))
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "E2-nonstationary", "xi_pair": list(XI_PAIR), "rms": RMS,
         "n_replica": N_REPLICA, "sigmas": list(SIGMAS), "configs": 6},
        indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
