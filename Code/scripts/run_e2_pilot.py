#!/usr/bin/env python3
"""E2 先导：固定带宽（M6）与局部风险选尺（M7）的对照。

流程（方案第 12–13、18 节）：
  1. 对观测掩膜逐带宽估计 K(σ)、有效性与零点位移；
  2. 用跨尺度差商估计局部斜率 B，得偏差代理 D(σ) = t·B；
  3. 生成 24 份内层扰动副本，在同一锚点上取样本方差 V(σ)；
  4. 风险 R = D² + c_v·V，闭环动态规划选尺；
  5. 与解析真值比较 MAE、峰值误差与有效率。

内层扰动的随机流与外层真值完全分离；估计器不使用任何真值。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import evaluate, geometry, perturbation, select, sdf, shapes  # noqa: E402
from sdfgeo import experiment  # noqa: E402
from sdfgeo.grid import Grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "runs" / f"E2pilot_{STAMP}"

SIGMAS = (0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
N_REPLICA = 24
XI_LIB = (1.5, 3.0, 6.0)
RMS_INNER = 0.35
C_V = (0.25, 1.0, 4.0)
GAMMA = (0.0, 0.05, 0.2)
U0 = 1e-3
R0 = 0.01


def run_case(sname, clean, lam, A, h, phase, psi, seed):
    grid = Grid(int(np.ceil(80 / h)), int(np.ceil(80 / h)), (h, h),
                origin=(phase[0] * h, phase[1] * h))
    L = clean.perimeter()
    m = int(round(L / lam))
    eta = shapes.integer_cycle_eta(A, m, phase=psi)
    case, aux = experiment.build_case(clean, eta, grid, sigmas=SIGMAS,
                                      case_id=f"{sname}_lam{lam}", meta={"lambda_mm": L / m})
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

    # ---- 内层扰动副本：估计方差 V
    rng = np.random.default_rng(seed)
    reps = np.zeros((N_REPLICA, N, J))
    ok_rep = np.zeros((N_REPLICA, N, J), bool)
    for k in range(N_REPLICA):
        xi = XI_LIB[k % len(XI_LIB)]
        mp, _, _, _, _ = perturbation.perturb_mask(ring.points, ring.normal, grid,
                                                   RMS_INNER, xi, rng)
        Fp = sdf.signed_edt(mp, grid)
        rp = sdf.main_ring(sdf.extract_rings(mp, grid))
        pp, nn, sp = sdf.anchors(rp, 0.5)
        for j, sg in enumerate(SIGMAS):
            b = geometry.estimate_curve(Fp, grid, pp, nn, sg)
            mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp, {"k": b["kappa"]}, b["valid"])
            reps[k, :, j] = mapp["k"]
            ok_rep[k, :, j] = mapp["valid"]
    V = np.nanvar(np.where(ok_rep, reps, np.nan), axis=0)
    V = np.where(np.isfinite(V), V, np.inf)

    # ---- 偏差代理 D：跨尺度差商
    B, _ = select.bias_from_difference_quotients(K, np.asarray(SIGMAS) ** 2 / 2, valid & np.isfinite(K))
    T = np.asarray(SIGMAS) ** 2 / 2
    D = T[None, :] * B[:, None]

    ref = case.ref_kappa
    rows = []
    # M6 固定带宽
    for j, sg in enumerate(SIGMAS):
        err, out = experiment.evaluate_case(case, aux, j)
        rows.append(dict(case=case.case_id, method="M6", sigma=sg, c_v=np.nan, gamma=np.nan,
                         **{k: err[k] for k in ("mae", "rmse", "valid_frac", "n_valid")},
                         dice=aux and 0.0))
    # M7 逐点选尺
    for c_v in C_V:
        R, u = select.local_risk(D, V, c_v, U0)
        for gamma in GAMMA:
            sol = select.solve_cycle(R, np.asarray(SIGMAS), gamma=gamma, r0=R0,
                                     valid=valid & np.isfinite(R))
            idx = sol["indices"]
            ksel = np.where(idx >= 0, K[np.arange(N), np.clip(idx, 0, J - 1)], np.nan)
            ks = np.where(sol["fallback"], np.nan, ksel)
            out, _ = evaluate.map_to_estimate(
                aux["ref_pts"], ring.points, s_anchor, {"kappa": ks}, np.isfinite(ks)
            )
            err = evaluate.paired_errors(out["kappa"], ref, out["valid"])
            rows.append(dict(case=case.case_id, method="M7", sigma=np.nan, c_v=c_v, gamma=gamma,
                             **{k: err[k] for k in ("mae", "rmse", "valid_frac", "n_valid")},
                             sigma_used_median=float(np.nanmedian(np.where(sol["fallback"], np.nan,
                                                                          np.asarray(SIGMAS)[np.clip(idx, 0, J - 1)])))))
    # ---- M7-consistency：最小的一致尺度（不依赖偏差模型）
    sig = np.asarray(SIGMAS)
    for c in (1.0, 1.96):
        chosen = np.full(N, J - 1, dtype=int)
        found = np.zeros(N, bool)
        for j in range(J - 1):
            dk = np.abs(K[:, j] - K[:, j + 1])
            thr = c * np.sqrt(np.maximum(V[:, j] + V[:, j + 1], 0))
            okj = (dk <= thr) & valid[:, j] & valid[:, j + 1] & ~found
            chosen[okj] = j
            found |= okj
        ksel = K[np.arange(N), chosen]
        ks = np.where(valid[np.arange(N), chosen], ksel, np.nan)
        out, _ = evaluate.map_to_estimate(aux["ref_pts"], ring.points, s_anchor,
                                          {"kappa": ks}, np.isfinite(ks))
        err = evaluate.paired_errors(out["kappa"], ref, out["valid"])
        rows.append(dict(case=case.case_id, method=f"M7cons_c{c:g}", sigma=np.nan,
                         c_v=np.nan, gamma=c,
                         **{k: err[k] for k in ("mae", "rmse", "valid_frac", "n_valid")},
                         sigma_used_median=float(np.median(sig[chosen]))))

    return rows, dict(shape=sname, lam=lam, A=A, h=h, m=m, lambda_eff=L / m)


def main():
    import pandas as pd

    OUT.mkdir(parents=True, exist_ok=True)
    cases = [
        ("circle", shapes.Circle(20, (40, 40)), 16.0, 0.5),
        ("circle", shapes.Circle(20, (40, 40)), 8.0, 0.5),
        ("ellipse", shapes.Ellipse(30, 18, center=(40, 40)), 16.0, 0.5),
        ("ellipse", shapes.Ellipse(30, 18, center=(40, 40)), 8.0, 0.5),
        ("flower", shapes.Flower(20, 0.06, 4, center=(40, 40)), 16.0, 0.5),
        ("flower", shapes.Flower(20, 0.06, 4, center=(40, 40)), 8.0, 0.5),
    ]
    allrows, meta = [], []
    t0 = time.time()
    for i, (s, c, lam, A) in enumerate(cases):
        rows, m = run_case(s, c, lam, A, 1.0, (0.0, 0.0), 0.0, seed=1000 + i)
        allrows.extend(rows)
        meta.append(m)
        print(f"[{i+1}/{len(cases)}] {s} lam={lam} {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(allrows)
    df.to_csv(OUT / "cases.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "E2-pilot", "stamp": STAMP, "sigmas": list(SIGMAS),
         "n_replica": N_REPLICA, "xi_library": list(XI_LIB), "rms_inner_mm": RMS_INNER,
         "c_v": list(C_V), "gamma": list(GAMMA), "cases": meta,
         "note": "M6/M7 参数未在开发集锁定；本表仅用于可行性"},
        indent=1), encoding="utf-8")

    m6 = df[df.method == "M6"].groupby("case").mae.min()
    print("\n== MAE ==")
    piv = df.pivot_table(index="case", columns="method", values="mae", aggfunc="min")
    piv["M6_best"] = m6
    print(piv.round(4).to_string())
    print(f"\ndone {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
