#!/usr/bin/env python3
"""M0–M5 横向对比实验 B：ACDC 真实掩膜上的稳定性—结构保留联合曲线。

对每例（默认前 N 例）ACDC 舒张末期中段掩膜，对六种估计器与各自尺度参数：
  1. 误差过程 A（合成扰动，K=8 份，RMS 0.35 mm，ξ=3 mm）：
     每锚点曲率标准差 SD(σ)，患者内中位 → U(σ)=1.96·median_s SD(s,σ)
  2. 误差过程 B（图像驱动分割参数集合，5 个 Otsu 预平滑设置）：
     同上定义 U_obs(σ)
  3. 结构保留（未扰动专家掩膜）：幅度 amp=p95−p5 与峰数 peaks（prominence 0.01），
     相对该方法最小尺度参数处的值归一：R(σ)=amp(σ)/amp(σ_min)
  4. 联合量：R*(ε)=max_{σ:U(σ)≤ε} R(σ)；可行标志 1[S(ε,ρ)≠∅]

输出：runs/methods_acdc_<stamp>/{curves.csv, patients.csv, summary.txt, manifest.json}

用法：python3 scripts/run_methods_acdc.py [n_patients=12] [K=8]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdfgeo import evaluate, io_cmr, methods, perturbation, sdf  # noqa: E402
from run_observer_pairs import SMOOTH_PX, segmenting  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"methods_acdc_{time.strftime('%Y%m%d_%H%M%S')}"

Z = 1.959964
PROM = 0.01
DICE_GATE = 0.70
RMS, XI = 0.35, 3.0
EPS = (0.005, 0.01, 0.02, 0.04)
RHOS = (0.1, 0.2, 0.3, 0.5)

PARAMS = {
    "M0": [0.0],
    "M1": [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0],
    "M2": [1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0],
    "M3": [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0],
    "M4": [3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
    "M5": [1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0],
}
MIN_PARAM_REF = {"M0": 0.0, "M1": 1.0, "M2": 1.5, "M3": 1.0, "M4": 3.0, "M5": 1.5}


def stat_amp_peaks(k: np.ndarray):
    ok = np.isfinite(k)
    if ok.sum() < 5:
        return np.nan, 0
    kk = np.where(ok, k, 0.0)
    amp = float(np.nanpercentile(k, 95) - np.nanpercentile(k, 5))
    pk, _ = find_peaks(kk, prominence=PROM)
    return amp, int(len(pk))


def estimate_all_versions(mask, grid, pts0, ring0, anchor_ds=0.5, prep=None):
    """在给定掩膜上运行全部方法×参数；返回 {method: {param: kappa_vec}}（映射到 pts0）。"""
    out = {}
    prep = {} if prep is None else prep
    for meth in methods.METHODS:
        out[meth] = {}
        for par in PARAMS[meth]:
            est = methods.estimate_mask(mask, grid, meth, par, prepared=prep)
            mapp, _ = evaluate.map_to_estimate(
                pts0, ring0.points, est["s"], {"k": est["kappa"]}, est["valid"])
            out[meth][par] = mapp["k"]
    return out


def run_one(args):
    pdir, K = args
    name = pdir.name
    try:
        img, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    except Exception:  # noqa: BLE001
        return None
    ring0 = sdf.main_ring(sdf.extract_rings(mask, grid))
    pts0, nrm0, _ = sdf.anchors(ring0, 0.5)
    N = len(pts0)

    # 基准（专家掩膜）各方法估计
    base = estimate_all_versions(mask, grid, pts0, ring0)
    rows_curve = []
    amp0, pk0 = {}, {}
    for meth in methods.METHODS:
        for par in PARAMS[meth]:
            k = base[meth][par]
            a_, p_ = stat_amp_peaks(k)
            amp0[(meth, par)], pk0[(meth, par)] = a_, p_
    for meth in methods.METHODS:
        aref = amp0[(meth, MIN_PARAM_REF[meth])]
        pref = max(pk0[(meth, MIN_PARAM_REF[meth])], 1)
        for par in PARAMS[meth]:
            amp, pk = amp0[(meth, par)], pk0[(meth, par)]
            rows_curve.append(dict(
                patient=name, method=meth, param=par,
                amp=amp, peaks=pk,
                amp_ret=amp / aref if aref and np.isfinite(aref) else np.nan,
                peak_ret=pk / pref,
                valid_frac=float(np.isfinite(base[meth][par]).mean()),
                sd_syn=np.nan, sd_obs=np.nan, u_syn=np.nan, u_obs=np.nan))

    # 误差过程 A：合成扰动 K 份
    rng = np.random.default_rng(int(name[7:]) + 8888)
    reps = {(m, p): np.full((K, N), np.nan) for m in methods.METHODS for p in PARAMS[m]}
    for k in range(K):
        mp, *_ = perturbation.perturb_mask(ring0.points, ring0.normal, grid, RMS, XI, rng)
        try:
            ringp = sdf.main_ring(sdf.extract_rings(mp, grid))
        except Exception:  # noqa: BLE001
            continue
        ests = estimate_all_versions(mp, grid, pts0, ringp)
        for meth in methods.METHODS:
            for par in PARAMS[meth]:
                reps[(meth, par)][k] = ests[meth][par]
    done_k = np.all([np.isfinite(reps[(m, PARAMS[m][0])]).any(axis=1) for m in methods.METHODS], axis=0).sum()

    # 误差过程 B：观察者集合（Otsu 预平滑 5 档，Dice≥0.70）
    obs_masks = []
    for sm in SMOOTH_PX:
        o = segmenting(img, mask, sm)
        if evaluate.dice(o, mask) >= DICE_GATE:
            obs_masks.append((sm, o))
    obs_reps = {(m, p): np.full((len(obs_masks), N), np.nan) for m in methods.METHODS for p in PARAMS[m]}
    for j, (sm, o) in enumerate(obs_masks):
        ring_o = sdf.main_ring(sdf.extract_rings(o, grid))
        ests = estimate_all_versions(o, grid, pts0, ring_o)
        for meth in methods.METHODS:
            for par in PARAMS[meth]:
                obs_reps[(meth, par)][j] = ests[meth][par]

    for (meth, par) in reps:
        sd_syn = np.nanstd(reps[(meth, par)], axis=0, ddof=1)
        u_syn = Z * float(np.nanmedian(sd_syn))
        u_obs = np.nan
        if len(obs_masks) >= 3:
            sd_obs = np.nanstd(obs_reps[(meth, par)], axis=0, ddof=1)
            u_obs = Z * float(np.nanmedian(sd_obs))
        for r in rows_curve:
            if r["method"] == meth and r["param"] == par:
                r.update(sd_syn=float(np.nanmedian(sd_syn)), u_syn=u_syn, u_obs=u_obs,
                         K_eff=int(done_k), n_obs=len(obs_masks))
    for r in rows_curve:
        r["patient"] = name
    return rows_curve


def main():
    n_pat = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))[:n_pat]
    t0 = time.time()
    rows = []
    from multiprocessing import Pool

    with Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, [(d, K) for d in dirs]), 1):
            if r:
                rows.extend(r)
            print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "curves.csv", index=False)

    # 汇总：每方法×参数的中位 U 与中位 R
    g = df.groupby(["method", "param"]).agg(
        u_syn=("u_syn", "median"), u_obs=("u_obs", "median"),
        amp_ret=("amp_ret", "median"), peak_ret=("peak_ret", "median"),
        valid_frac=("valid_frac", "median"), n=("patient", "nunique")).reset_index()
    g.to_csv(OUT / "curves_summary.csv", index=False)

    # R*(ε) per method（离散参数网格）
    rstar = []
    for meth in methods.METHODS:
        sub = df[df.method == meth]
        pars = PARAMS[meth]
        for eps in EPS:
            vals, n_feas = [], 0
            for pid, gg in sub.groupby("patient"):
                u = gg.set_index("param").u_syn
                r = gg.set_index("param").amp_ret
                ok = u.index[(u.values <= eps) & np.isfinite(r.values)]
                if len(ok):
                    n_feas += 1
                    vals.append(float(r.loc[ok].max()))
            rstar.append(dict(method=meth, eps=eps, n_feas=n_feas, n=sub.patient.nunique(),
                              rstar_median=float(np.median(vals)) if vals else np.nan,
                              rstar_q25=float(np.percentile(vals, 25)) if vals else np.nan,
                              rstar_q75=float(np.percentile(vals, 75)) if vals else np.nan))
    rs = pd.DataFrame(rstar)
    rs.to_csv(OUT / "rstar_summary.csv", index=False)

    # 配对比较：在相同稳定性条件（U≤eps）下，各方法 R* 的差异
    txt = ["== U and R by method/param ==", g.round(4).to_string(index=False),
           "", "== R*(eps) on synthetic perturbation ==", rs.round(3).to_string(index=False)]
    (OUT / "summary.txt").write_text("\n".join(txt), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "methods_acdc", "n_patients": n_pat, "K": K,
         "rms": RMS, "xi": XI, "params": PARAMS, "eps": list(EPS),
         "dice_gate": DICE_GATE, "smooth_px": list(SMOOTH_PX),
         "definition": "U=1.96*median_s SD; R=amp/amp(param_min); R*=max R s.t. U<=eps"},
        indent=1), encoding="utf-8")
    print("\n".join(txt))
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
