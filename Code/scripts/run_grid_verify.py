#!/usr/bin/env python3
"""实验 A（第二遍）：把插值给出的候选带宽代回曲率估计器直接计算 U 与 R。

对象：ACDC 主方法 M1，两条分析线
  synthetic ：24 份混合副本（本脚本重新生成，种子固定；另以 8+8×3 种 ξ 的
              相同种子做 24 份混合样本 SD；副本仅用于 U）
  observer  ：5 个 Otsu 预平滑设置（相当于全部 5 份“副本”），Dice ≥ 0.70 的
              设置保留（与原分析一致）；pilot 全样本另存

对第一遍（grid_feasibility）的每个候选带宽（R*(ε) 最大保留点与首次稳定点），
在该带宽直接估计未扰动掩膜与每份副本的曲率，得到：
  U_dir(σ) = 1.96 × median_s SD_direct(s, σ)
  R_dir(σ) = amp_direct(σ) / amp_direct(1.5)
并以同一规则重新判定每例每个 (ε, ρ) 是否可行（可行 = 直接验证的 U≤ε 且
R≥ρ，或候选带宽处插值判定可行且直接验证一致）。逐例给出两遍判定差异
类别：both / only_c / only_d / neither / not_verified。

输出：runs/grid_verify_<stamp>/{verify_points.csv, grid_case.csv,
      grid_summary.csv, summary.txt, peaks_case.csv}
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
from run_observer_pairs import SMOOTH_PX, segmenting  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"grid_verify_{time.strftime('%Y%m%d_%H%M%S')}"
PRE = ROOT / "runs" / "grid_feasibility_20261217_121020"
SIG = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
EPS = (0.005, 0.01, 0.02, 0.04)
RHOS = (0.1, 0.2, 0.3, 0.5, 0.7)
Z = 1.959964
RMS_INNER = 0.35
XI_LIB = (1.5, 3.0, 6.0)
K_TOTAL = 24
DICE_GATE = 0.70
PROM = 0.01
MAX_OFFSET = 2.0


def amp_peaks(k):
    ok = np.isfinite(k)
    if ok.sum() < 5:
        return np.nan, 0
    kk = np.where(ok, k, 0.0)
    from scipy.signal import find_peaks
    amp = float(np.nanpercentile(k, 95) - np.nanpercentile(k, 5))
    pk, _ = find_peaks(kk, prominence=PROM)
    return amp, int(len(pk))


def estimate_at(kind, F, grid, pts, ring, sigmas):
    """返回 {σ: kappa on pts}，一次性对所有带宽计算。

    kind == 'base'：pts 即观测轮廓自身的锚点，直接估计（不经映射）；
    其余：把观测轮廓的锚点曲率映射到参考锚点 pts。"""
    out = {}
    pp, nn, sp = sdf.anchors(ring, 0.5)
    for sg in sigmas:
        b = geometry.estimate_curve(F, grid, pp, nn, sg)
        if kind == "base":
            out[sg] = np.where(b["valid"], b["kappa"], np.nan)
        else:
            mapp, _ = evaluate.map_to_estimate(pts, ring.points, sp, {"k": b["kappa"]}, b["valid"])
            out[sg] = mapp["k"]
    return out


def run_one(args):
    name, cand = args
    pdir = DATA / name
    img, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    ring0 = sdf.main_ring(sdf.extract_rings(mask, grid))
    pts, _, _ = sdf.anchors(ring0, 0.5)
    N = len(pts)
    # 需要直接验证的带宽集合：候选 + 1.5
    need_syn = sorted(set([1.5] + list(SIG) + cand.get("synthetic", [])))
    need_obs = sorted(set([1.5] + list(SIG) + cand.get("observer", [])))
    need_pil = sorted(set([1.5] + list(SIG) + cand.get("observer_pilot", [])))

    F0 = sdf.signed_edt(mask, grid)
    base_syn = estimate_at("base", F0, grid, pts, ring0, need_syn)
    base_obs = estimate_at("base", F0, grid, pts, ring0, need_obs)
    base_pil = estimate_at("base", F0, grid, pts, ring0, need_pil)

    # 合成 24 份副本：与 run_scale_map_strat 的种子规则一致（seed = idx + 7727），
    # ξ 按 k % 3 轮换（各 8 份），K=24
    seed = int(name[7:]) + 7727
    rng = np.random.default_rng(seed)
    reps_syn = {sg: np.full((K_TOTAL, N), np.nan) for sg in need_syn}
    for k in range(K_TOTAL):
        xi = XI_LIB[k % len(XI_LIB)]
        mp, _, _, _, _ = perturbation.perturb_mask(ring0.points, ring0.normal, grid,
                                                   RMS_INNER, xi, rng)
        try:
            rp = sdf.main_ring(sdf.extract_rings(mp, grid))
        except Exception:  # noqa: BLE001
            continue
        Fp = sdf.signed_edt(mp, grid)
        est = estimate_at("rep", Fp, grid, pts, rp, need_syn)
        for sg in need_syn:
            reps_syn[sg][k] = est[sg]

    # 观察者（Otsu 五档）
    kept = []
    for sm in SMOOTH_PX:
        o = segmenting(img, mask, sm)
        if evaluate.dice(o, mask) >= DICE_GATE:
            kept.append((sm, o))
    reps_obs = {sg: [] for sg in need_obs}
    reps_pil = {sg: [] for sg in need_pil}
    for sm, o in kept:
        ro = sdf.main_ring(sdf.extract_rings(o, grid))
        Fo = sdf.signed_edt(o, grid)
        est = estimate_at("obs", Fo, grid, pts, ro, sorted(set(need_obs) | set(need_pil)))
        for sg in need_obs:
            reps_obs[sg].append(est[sg])
        for sg in need_pil:
            reps_pil[sg].append(est[sg])

    def direct_stats(base, rep_list):
        rows = {}
        amp15, pk15 = amp_peaks(base[1.5])
        for sg in sorted(base):
            if isinstance(rep_list, dict):
                K = np.vstack(rep_list[sg]) if len(rep_list[sg]) else None
                nrep = sum(1 for v in rep_list[sg] if np.isfinite(v).any())
            else:
                K = np.vstack(rep_list[sg]) if len(rep_list[sg]) else None
                nrep = len(rep_list[sg])
            if K is not None and len(K) >= (3 if not isinstance(rep_list, dict) else 2):
                dd = 0 if isinstance(rep_list, dict) else 1
                sd = np.nanstd(K, axis=0, ddof=dd)
                u = Z * float(np.nanmedian(sd))
            else:
                u = np.nan
            amp, pk = amp_peaks(base[sg])
            rows[float(sg)] = dict(U=u, amp=amp, R=amp / amp15 if amp15 > 0 else np.nan,
                                   peaks=pk, Rpk=pk / pk15 if pk15 > 0 else np.nan,
                                   n_rep=nrep)
        return rows

    res = {}
    res["synthetic"] = direct_stats(base_syn, reps_syn)
    res["observer"] = direct_stats(base_obs, reps_obs)
    res["observer_pilot"] = direct_stats(base_pil, reps_pil)
    return name, res, len(kept)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cd = pd.read_csv(PRE / "candidates.csv")
    rsp = pd.read_csv(PRE / "rstar_pre.csv")
    # 每个数据集每例的候选带宽
    need = {}
    for ds in ("synthetic", "observer", "observer_pilot"):
        d = cd[cd.dataset == ds]
        m = {}
        for pid, g in d.groupby("patient"):
            m[pid] = sorted(set(np.round(g.sigma.values, 4)))
        # 还需包含 R*(ε) 的点
        for pid, g in rsp[rsp.dataset == ds].groupby("patient"):
            extra = sorted(set(np.round(g.sigma_c.dropna().values, 4)))
            m[pid] = sorted(set(m.get(pid, [])) | set(extra))
        need[ds] = m
    cand = {}
    for pid in [p.name for p in sorted(DATA.glob("patient*"))]:
        cand[pid] = {ds: need[ds].get(pid, []) for ds in need}
    t0 = time.time()
    from multiprocessing import Pool
    rows = []
    with Pool(3) as pool:
        for k, (name, res, nkept) in enumerate(pool.imap_unordered(run_one, list(cand.items())), 1):
            rows.append((name, res, nkept))
            if k % 10 == 0:
                print(f"[{k}/{len(cand)}] {time.time()-t0:.0f}s", flush=True)

    # 写 verify_points.csv
    pts_rows = []
    for name, res, nkept in rows:
        for ds, rr in res.items():
            for sg, v in rr.items():
                pts_rows.append(dict(dataset=ds, patient=name, sigma=sg, **v, n_levels=nkept))
    vp = pd.DataFrame(pts_rows)
    vp.to_csv(OUT / "verify_points.csv", index=False)

    # 逐例逐 (eps,rho) 判定：可行 = 存在 σ∈候选∪网格 使 U_dir≤ε 且 R_dir≥ρ 与插值一致
    # 直接用直接验证值在“候选带宽（含 1.5 与所有被点名的候选）∪原网格”上判定
    pre = pd.read_csv(PRE / "grid_pre.csv")
    pre = pre[pre.dataset != "observer_pilot"]
    out_rows = []
    for (ds, pid), g in pre.groupby(["dataset", "patient"]):
        v = vp[(vp.dataset == ds) & (vp.patient == pid)]
        sig_av = sorted(set(v.sigma.values))
        ud = v.set_index("sigma").U.reindex(sig_av).values
        rd = v.set_index("sigma").R.reindex(sig_av).values
        # 插值候选点处若有直接值，用直接值；其余网格点（仅 1.5 可能有）无法直接验证，用原网格判定
        for e in EPS:
            for rho in RHOS:
                G = g[(np.isclose(g.eps, e)) & (np.isclose(g.rho, rho))]
                if len(G) == 0:
                    continue
                feas_c = bool(G.feas_c.iloc[0]); feas_d = bool(G.feas_d.iloc[0])
                # 直接验证判定：候选集合中任一 σ 同时满足
                ok_dir = (ud <= e) & (rd >= rho)
                feas_v = bool(np.nansum(ok_dir) > 0)
                if feas_c:
                    cls = "both" if feas_v else "only_c"
                else:
                    cls = "only_d" if feas_v else "neither"
                out_rows.append(dict(dataset=ds, patient=pid, eps=e, rho=rho,
                                     feas_d=feas_d, feas_c=feas_c, feas_verified=feas_v,
                                     cls=cls))
    gc = pd.DataFrame(out_rows)
    gc.to_csv(OUT / "grid_case.csv", index=False)

    # 复现性检查：直接验证在原始网格上的 U、R 与第一遍是否一致
    pre_r = pd.read_csv(PRE / "rstar_pre.csv")
    chk = []
    for (ds, pid), g in pre_r.groupby(["dataset", "patient"]):
        v = vp[(vp.dataset == ds) & (vp.patient == pid)].set_index("sigma")
        for sg in SIG:
            if float(sg) in v.index:
                chk.append(dict(dataset=ds, patient=pid, sigma=float(sg),
                                U_direct=v.loc[float(sg), "U"], R_direct=v.loc[float(sg), "R"]))
    pd.DataFrame(chk).to_csv(OUT / "repro_grid_check.csv", index=False)

    rng = np.random.default_rng(20261217)
    summ = []
    for (ds, e, rho), g in gc.groupby(["dataset", "eps", "rho"], sort=False):
        n = len(g)
        nd = int(g.feas_d.sum()); nc = int(g.feas_c.sum()); nv = int(g.feas_verified.sum())
        d = g.feas_verified.values.astype(float) - g.feas_d.values.astype(float)
        idx = rng.integers(0, n, size=(10000, n))
        md = d[idx].mean(axis=1)
        cls = g.cls.value_counts().to_dict()
        summ.append(dict(dataset=ds, eps=e, rho=rho, n=n, n_feas_d=nd, n_feas_verified=nv,
                         pct_d=100 * nd / n, pct_verified=100 * nv / n,
                         diff_pp=100 * d.mean(), ci_lo_pp=100 * np.percentile(md, 2.5),
                         ci_hi_pp=100 * np.percentile(md, 97.5),
                         n_both=cls.get("both", 0), n_only_c=cls.get("only_c", 0),
                         n_only_d=cls.get("only_d", 0), n_neither=cls.get("neither", 0)))
    sm = pd.DataFrame(summ)
    sm.to_csv(OUT / "grid_summary.csv", index=False)
    print(sm.round(1).to_string(index=False))
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "Experiment A pass 2 direct verification",
         "pre": PRE.name, "gamma": "no interpolation used for verification; U,R recomputed at candidate sigma",
         "prom": PROM, "max_offset": MAX_OFFSET, "K_total": K_TOTAL, "xi": list(XI_LIB),
         "rms": RMS_INNER, "dice_gate": DICE_GATE}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
