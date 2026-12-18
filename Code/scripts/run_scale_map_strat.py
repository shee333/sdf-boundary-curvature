#!/usr/bin/env python3
"""尺度图分层：三种相关长度各自的标准差与稳定带宽。

第二轮评审要求把 24 份副本按 ξ=1.5/3/6 分层（各 8 份），报告患者带宽的
中位数、IQR、患者重抽区间、未达标与不可计算比例；并在部分病例上用新增
独立种子检查 8 份副本的抽样波动。

与 run_scale_map.py 的区别只在输出：同时保存 sd_all 与 sd_xi{k}，并对前
20 例追加 24 份新种子副本，比较 8/16/24 份时的患者带宽。

输出：runs/scalemapstrat_<stamp>/{anchors.parquet, patients.csv,
      summary_xi.csv, level_counts.csv, replica_check.csv}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdfgeo import evaluate, geometry, io_cmr, perturbation, sdf  # noqa: E402
from run_scale_map import RMS_INNER, SIGMAS, XI_LIB, Z, septal_arc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"scalemapstrat_{time.strftime('%Y%m%d_%H%M%S')}"
N_REPLICA = 24
EPS_LIST = (0.005, 0.01, 0.02, 0.04)
CHECK_PATIENTS = 20


def cont_bandwidth(sd, eps):
    """sd: (n_anchor, n_sigma) -> 患者中位 SD 曲线上的连续根。"""
    med = np.nanmedian(sd, axis=0)
    ok = np.isfinite(med) & (med > 0)
    if ok.sum() < 3:
        return np.nan
    f = PchipInterpolator(np.log(np.asarray(SIGMAS)[ok]), np.log(med[ok]), extrapolate=False)
    g = np.exp(np.linspace(np.log(np.asarray(SIGMAS)[ok][0]),
                           np.log(np.asarray(SIGMAS)[ok][-1]), 400))
    v = np.exp(f(np.log(g)))
    m = Z * v <= eps
    return float(g[np.argmax(m)]) if m.any() else np.inf


def anchor_bandwidth(sd, valid, eps):
    ok = (sd <= eps / Z) & valid & np.isfinite(sd)
    sm = np.full(sd.shape[0], np.inf)
    for j in range(sd.shape[1] - 1, -1, -1):
        sm[ok[:, j]] = SIGMAS[j]
    return sm


def run_one(pdir: Path):
    name = pdir.name
    try:
        img, mask, grid, qc = io_cmr.load_acdc(pdir, "ED")
    except Exception as e:  # noqa: BLE001
        return None, [], None, []
    import nibabel as nib
    info = {}
    for line in (pdir / "Info.cfg").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    frame = int(info.get("ED", 1))
    gt, _, zooms = io_cmr.load_nifti(pdir / f"{name}_frame{frame:02d}_gt.nii.gz")
    ax = int(np.argmax(zooms))
    rv = np.take(gt, qc.slice_index, axis=ax) == io_cmr.RV_LABEL

    main = sdf.main_ring(sdf.extract_rings(mask, grid))
    F = sdf.signed_edt(mask, grid)
    pts, nrm, s_anchor = sdf.anchors(main, 0.5)
    N, J = len(pts), len(SIGMAS)

    K0 = np.full((N, J), np.nan)
    V0 = np.zeros((N, J), bool)
    for j, sg in enumerate(SIGMAS):
        r = geometry.estimate_curve(F, grid, pts, nrm, sg)
        K0[:, j], V0[:, j] = r["kappa"], r["valid"]

    def draw(seed, n_rep):
        rng = np.random.default_rng(seed)
        reps = np.full((n_rep, N, J), np.nan)
        for k in range(n_rep):
            xi = XI_LIB[k % len(XI_LIB)]
            mp, _, _, _, _ = perturbation.perturb_mask(main.points, main.normal, grid,
                                                       RMS_INNER, xi, rng)
            Fp = sdf.signed_edt(mp, grid)
            rp = sdf.main_ring(sdf.extract_rings(mp, grid))
            pp, nn, sp = sdf.anchors(rp, 0.5)
            for j, sg in enumerate(SIGMAS):
                b = geometry.estimate_curve(Fp, grid, pp, nn, sg)
                mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp,
                                                   {"k": b["kappa"]}, b["valid"])
                reps[k, :, j] = mapp["k"]
        return reps

    seed = int(name[7:]) + 7727
    reps = draw(seed, N_REPLICA)
    sd_all = np.nanstd(reps, axis=0)
    sd_xi = {}
    for xi in XI_LIB:
        idx = [k for k in range(N_REPLICA) if XI_LIB[k % len(XI_LIB)] == xi]
        sd_xi[xi] = np.nanstd(reps[idx], axis=0)

    sept, d_rv = septal_arc(pts, nrm, rv, grid)
    rows = []
    for i in range(N):
        rec = dict(patient=name, anchor=i, s_mm=float(s_anchor[i]),
                   septal=bool(sept[i]), kappa=float(K0[i, 2]))
        for j, sg in enumerate(SIGMAS):
            rec[f"sd_all_{sg:g}"] = float(sd_all[i, j])
            for xi in XI_LIB:
                rec[f"sd_xi{xi:g}_{sg:g}"] = float(sd_xi[xi][i, j])
        rows.append(rec)

    summ = dict(patient=name, ok=True, n_anchor=N, spacing_mm=float(grid.hx))
    for tag, sd in [("mix", sd_all)] + [(f"xi{xi:g}", sd_xi[xi]) for xi in XI_LIB]:
        summ[f"reportable_{tag}"] = float(np.isfinite(anchor_bandwidth(sd, V0, 0.01)).mean())
        for eps in EPS_LIST:
            summ[f"cont_{tag}_{eps:g}"] = cont_bandwidth(sd, eps)

    # 前 20 例：新增独立种子 24 份，检查副本数的影响
    checks = []
    if int(name[7:]) <= CHECK_PATIENTS:
        reps2 = draw(seed + 90000, N_REPLICA)
        for n in (8, 16, 24):
            sd = np.nanstd(reps2[:n], axis=0)
            checks.append({"patient": name, "n_replica": n,
                           "sigma_0.01": cont_bandwidth(sd, 0.01)})
    return summ, rows, None, checks


def main():
    import pandas as pd
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))
    t0 = time.time()
    summ, pts_rows, checks = [], [], []
    with Pool(3) as pool:
        for k, (s, r, _, c) in enumerate(pool.imap_unordered(run_one, dirs, chunksize=1), 1):
            if s:
                summ.append(s)
            pts_rows.extend(r)
            checks.extend(c)
            if k % 10 == 0:
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    pat = pd.DataFrame(summ)
    pat.to_csv(OUT / "patients.csv", index=False)
    anc = pd.DataFrame(pts_rows)
    anc.to_parquet(OUT / "anchors.parquet", index=False)
    pd.DataFrame(checks).to_csv(OUT / "replica_check.csv", index=False)

    # 分层汇总：患者带宽中位数、IQR、患者重抽区间、未达标/不可计算比例
    rows = []
    rng = np.random.default_rng(20261216)
    for tag in ["mix"] + [f"xi{xi:g}" for xi in XI_LIB]:
        for eps in EPS_LIST:
            v = pat[f"cont_{tag}_{eps:g}"].astype(float)
            nan = int(v.isna().sum())
            inf = int(np.isinf(v).sum())
            fin = v[np.isfinite(v)]
            if len(fin):
                bs = [np.median(rng.choice(fin.values, len(fin))) for _ in range(5000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
            else:
                lo = hi = np.nan
            rows.append(dict(stratum=tag, eps=eps, n=len(v), computable=len(v) - nan,
                             unreached=inf, not_computable=nan,
                             median=float(fin.median()) if len(fin) else np.nan,
                             q25=float(fin.quantile(.25)) if len(fin) else np.nan,
                             q75=float(fin.quantile(.75)) if len(fin) else np.nan,
                             ci_lo=float(lo), ci_hi=float(hi)))
    pd.DataFrame(rows).to_csv(OUT / "summary_xi.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # 0.01 容差下各档首次达标锚点数（混合），由 anchors 表重算
    sd_cols = [f"sd_all_{sg:g}" for sg in SIGMAS]
    sd = anc[sd_cols].values
    ok = (sd <= 0.01 / Z) & np.isfinite(sd)
    first = np.full(len(anc), np.inf)
    for j in range(len(SIGMAS) - 1, -1, -1):
        first[ok[:, j]] = SIGMAS[j]
    vc = pd.Series(first).value_counts().sort_index()
    pd.DataFrame({"sigma_first": vc.index.astype(float), "n_anchor": vc.values}) \
        .to_csv(OUT / "level_counts.csv", index=False)
    print("\n0.01 容差下首次达标锚点计数：")
    print(vc.to_string())

    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "scale_map_stratified", "n_replica": N_REPLICA,
         "xi_library": list(XI_LIB), "rms_inner_mm": RMS_INNER,
         "sigmas": list(SIGMAS), "z": Z,
         "definition": "SD within each xi stratum (8 replicas); continuous root on log-log patient median SD",
         "replica_check_patients": CHECK_PATIENTS}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
