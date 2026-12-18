#!/usr/bin/env python3
"""最低可报告尺度图：sigma_min(s; eps, alpha)。

对每位患者，用 K=24 份内层扰动副本估计每个锚点、每个带宽下的测量标准差
SD(s, sigma)。定义

    sigma_min(s) = min{ sigma : SD(s, sigma) <= eps / z_{1-alpha/2} }

即"在该位置，要把测量不确定度压到容差以内，至少需要多粗的带宽"。
若所有候选都不满足，记 sigma_min = inf（该位置不可报告）。

同时用右心室标签（ACDC 标签 1）在左室轮廓外侧的投影划分室间隔弧段与游离壁弧段。

证据层级 R1：只描述同一流程在指定扰动机制下的敏感性。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import evaluate, geometry, io_cmr, perturbation, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "runs" / f"scalemap_{STAMP}"

SIGMAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
N_REPLICA = 24
XI_LIB = (1.5, 3.0, 6.0)
RMS_INNER = 0.35
EPS = 0.01  # mm^-1
Z = 1.959964


def septal_arc(pts, nrm, rv, grid):
    """用右室腔到左室内膜的距离划分室间隔弧段。

    室间隔是左室内膜上离右室腔最近的一段。阈值固定 15 mm（室壁厚度量级），
    取包含最近点的连续弧段。返回 (布尔掩膜, 每个锚点到右室腔的距离)。
    """
    from scipy import ndimage as ndi

    d = ndi.distance_transform_edt(~rv, sampling=(grid.hy, grid.hx))
    j = (pts[:, 0] - grid.origin[0]) / grid.hx
    i = (pts[:, 1] - grid.origin[1]) / grid.hy
    dd = ndi.map_coordinates(d, [i, j])
    n = len(dd)
    raw = dd <= 15.0
    hit = np.zeros(n, bool)
    if not raw.any():
        return hit, dd
    im = int(np.argmin(dd))
    a = im
    steps = 0
    while raw[(a - 1) % n] and steps < n:
        a -= 1
        steps += 1
    b = im
    steps = 0
    while raw[(b + 1) % n] and steps < n:
        b += 1
        steps += 1
    k = a
    while True:
        hit[k % n] = True
        if k % n == b % n:
            break
        k += 1
    return hit, dd


def run_one(pdir: Path):
    name = pdir.name
    try:
        img, mask, grid, qc = io_cmr.load_acdc(pdir, "ED")
    except Exception as e:  # noqa: BLE001
        return None, [{"patient": name, "ok": False, "error": str(e)}], None
    # 重建切片以取 RV 标签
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

    rings = sdf.extract_rings(mask, grid)
    main = sdf.main_ring(rings)
    F = sdf.signed_edt(mask, grid)
    pts, nrm, s_anchor = sdf.anchors(main, 0.5)
    N = len(pts)
    J = len(SIGMAS)

    K0 = np.full((N, J), np.nan)
    V0 = np.zeros((N, J), bool)
    for j, sg in enumerate(SIGMAS):
        r = geometry.estimate_curve(F, grid, pts, nrm, sg)
        K0[:, j] = r["kappa"]
        V0[:, j] = r["valid"]

    rng = np.random.default_rng(int(name[7:]) + 7727)
    reps = np.full((N_REPLICA, N, J), np.nan)
    for k in range(N_REPLICA):
        xi = XI_LIB[k % len(XI_LIB)]
        mp, _, _, _, _ = perturbation.perturb_mask(main.points, main.normal, grid,
                                                   RMS_INNER, xi, rng)
        Fp = sdf.signed_edt(mp, grid)
        rp = sdf.main_ring(sdf.extract_rings(mp, grid))
        pp, nn, sp = sdf.anchors(rp, 0.5)
        for j, sg in enumerate(SIGMAS):
            b = geometry.estimate_curve(Fp, grid, pp, nn, sg)
            mapp, _ = evaluate.map_to_estimate(pts, rp.points, sp, {"k": b["kappa"]}, b["valid"])
            reps[k, :, j] = mapp["k"]
    sd = np.nanstd(reps, axis=0)

    def sigma_min_for(eps):
        thr = eps / Z
        ok = (sd <= thr) & V0 & np.isfinite(sd)
        sm = np.full(N, np.inf)
        for j in range(J - 1, -1, -1):  # 从粗到细，保证取最小满足者
            sm[ok[:, j]] = SIGMAS[j]
        return sm

    sig_min = sigma_min_for(EPS)
    sig_min_grid = {e: sigma_min_for(e) for e in (0.005, 0.01, 0.02, 0.04)}

    sept, d_rv = septal_arc(pts, nrm, rv, grid)
    rows = []
    for i in range(N):
        rec = dict(patient=name, anchor=i, s_mm=float(s_anchor[i]),
                   x_mm=float(pts[i, 0]), y_mm=float(pts[i, 1]),
                   septal=bool(sept[i]), d_rv=float(d_rv[i]),
                   kappa=float(K0[i, 2]) if np.isfinite(K0[i, 2]) else np.nan,
                   sigma_min=float(sig_min[i]))
        for j, sg in enumerate(SIGMAS):
            rec[f"sd_{sg:g}"] = float(sd[i, j]) if np.isfinite(sd[i, j]) else np.nan
        rows.append(rec)
    # 汇总
    def med(x):
        return float(np.median(x)) if len(x) else np.nan

    sm = sig_min
    summ = dict(
        patient=name, ok=True, spacing_mm=grid.hx, area_mm2=qc.lv_area_mm2,
        n_anchor=N, septal_frac=float(sept.mean()),
        reportable_frac=float(np.isfinite(sm).mean()),
        sigma_min_median=float(np.median(sm[np.isfinite(sm)])) if np.isfinite(sm).any() else np.inf,
        sigma_min_septal=med(sm[sept & np.isfinite(sm)]),
        sigma_min_lateral=med(sm[(~sept) & np.isfinite(sm)]),
        reportable_septal=float(np.isfinite(sm[sept]).mean()) if sept.any() else np.nan,
        reportable_lateral=float(np.isfinite(sm[~sept]).mean()) if (~sept).any() else np.nan,
        sd_at_sigma2=float(np.nanmedian(sd[:, SIGMAS.index(2.0)])),
        sd_at_sigma6=float(np.nanmedian(sd[:, SIGMAS.index(6.0)])),
    )
    for e, sm in sig_min_grid.items():
        fin = sm[np.isfinite(sm)]
        summ[f"sigma_min_eps{e:g}"] = float(np.median(fin)) if len(fin) else np.inf
        summ[f"reportable_eps{e:g}"] = float(np.isfinite(sm).mean())
    return summ, rows, dict(pts=pts, sd=sd, sept=sept, sig_min=sig_min)


def main():
    import pandas as pd
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))
    print(f"patients {len(dirs)}", flush=True)
    t0 = time.time()
    summ, pts_rows = [], []
    with Pool(3) as pool:
        for k, (s, r, _) in enumerate(pool.imap_unordered(run_one, dirs, chunksize=1), 1):
            if s:
                summ.append(s)
            pts_rows.extend(r)
            if k % 10 == 0:
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(summ).to_csv(OUT / "patients.csv", index=False)
    pd.DataFrame(pts_rows).to_parquet(OUT / "anchors.parquet")
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "scale_map", "stamp": STAMP, "sigmas": list(SIGMAS),
         "n_replica": N_REPLICA, "xi_library": list(XI_LIB), "rms_inner_mm": RMS_INNER,
         "eps_mm_inv": EPS, "z": Z, "reference": "R1",
         "definition": "sigma_min(s)=min{sigma: SD_s(sigma) <= eps/z}"}, indent=1),
        encoding="utf-8")
    df = pd.DataFrame(summ)
    print("\n== summary ==")
    print(df[["reportable_frac", "sigma_min_median", "sigma_min_septal",
              "sigma_min_lateral", "reportable_septal", "reportable_lateral"]]
          .median().round(3).to_string())
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
