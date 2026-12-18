#!/usr/bin/env python3
"""实验 A（定稿）：同一定义下离散网格、连续插值与直接验证。

统一 SD 定义：跨实现样本标准差（ddof=1）。每位患者：
  1. 在 6 个候选网格带宽 {1.5,2,3,4,6,8} mm 上，直接估计原掩膜与每份副本的
     曲率，得到 U_d(σ) = 1.96 × 中位锚点 SD，R_d(σ) = 幅度(σ)/幅度(1.5)。
  2. 连续判定：对 log σ–log U_d、log σ–log R_d 作 PCHIP（通过全部网格点），
     在 4000 点细网格上求全部可行区间（U≤ε 且 R≥ρ）。
  3. 对连续判定给出的候选带宽（可行集内 R 最大的点；以及每个可行区间的
     端点）把 σ 代回估计器，直接计算 U(σ)、R(σ)。候选带宽不超过 1。1805*N
     个，逐点直接估计。
  4. 逐例分类：both（离散可行且验证）、only_c（仅连续且验证）、
     interp_only（仅连续、直接验证未通过，标注插值估计）、only_d、neither。

两条分析线：synthetic（24 份混合副本，RMS 0.35 mm，ξ=1.5/3/6 各 8 份）、
observer（Otsu 5 档，Dice≥0.70，93 例）。

输出：runs/grid_final_<stamp>/{grid_case.csv, grid_summary.csv, rstar.csv,
      verify_points.csv, summary.txt}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdfgeo import evaluate, geometry, io_cmr, perturbation, sdf  # noqa: E402
from run_observer_pairs import SMOOTH_PX, segmenting  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"grid_final_{time.strftime('%Y%m%d_%H%M%S')}"
SIG = np.array([1.5, 2.0, 3.0, 4.0, 6.0, 8.0])
EPS = (0.005, 0.01, 0.02, 0.04)
RHOS = (0.1, 0.2, 0.3, 0.5, 0.7)
Z = 1.959964
RMS_INNER = 0.35
XI_LIB = (1.5, 3.0, 6.0)
K_TOTAL = 24
DICE_GATE = 0.70
PROM = 0.01
NGRID = 4000


def amp_peaks(k):
    ok = np.isfinite(k)
    if ok.sum() < 5:
        return np.nan, 0
    kk = np.where(ok, k, 0.0)
    a = float(np.nanpercentile(k, 95) - np.nanpercentile(k, 5))
    pk, _ = find_peaks(kk, prominence=PROM)
    return a, int(len(pk))


def kappa_at(F, grid, ring, pts, sigmas):
    pp, nn, sp = sdf.anchors(ring, 0.5)
    out = {}
    for sg in sigmas:
        b = geometry.estimate_curve(F, grid, pp, nn, sg)
        if pts is None:
            out[sg] = np.where(b["valid"], b["kappa"], np.nan)
        else:
            mapp, _ = evaluate.map_to_estimate(pts, ring.points, sp, {"k": b["kappa"]}, b["valid"])
            out[sg] = mapp["k"]
    return out


def run_one(pdir: Path):
    name = pdir.name
    img, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    ring0 = sdf.main_ring(sdf.extract_rings(mask, grid))
    pts, _, _ = sdf.anchors(ring0, 0.5)
    F0 = sdf.signed_edt(mask, grid)
    N = len(pts)

    # 观测掩膜（合成 24 份 + Otsu 保留档位）
    XMP = np.random.default_rng(int(name[7:]) + 7727)
    mask_list = []
    for k in range(K_TOTAL):
        mp, _, _, _, _ = perturbation.perturb_mask(ring0.points, ring0.normal, grid, RMS_INNER,
                                                   XI_LIB[k % len(XI_LIB)], XMP)
        mask_list.append(mp)
    obs_list = []
    for sm in SMOOTH_PX:
        o = segmenting(img, mask, sm)
        if evaluate.dice(o, mask) >= DICE_GATE:
            obs_list.append(o)

    # 首遍：网格处估计 + 副本曲率，得到 U_d、R_d
    base_grid = kappa_at(F0, grid, ring0, None, SIG)   # 原掩膜自身锚点
    base_R = None
    amp15, pk15 = amp_peaks(base_grid[1.5])
    R_grid = np.array([amp_peaks(base_grid[s])[0] / amp15 for s in SIG])

    def replica_sd(mask_list, sigmas):
        arr = {}
        for sg in sigmas:
            arr[sg] = np.full((len(mask_list), N), np.nan)
        for i, mp in enumerate(mask_list):
            try:
                rp = sdf.main_ring(sdf.extract_rings(mp, grid))
            except Exception:  # noqa: BLE001
                continue
            Fp = sdf.signed_edt(mp, grid)
            ks = kappa_at(Fp, grid, rp, pts, sigmas)
            for sg in sigmas:
                arr[sg][i] = ks[sg]
        return arr

    syn_sd = replica_sd(mask_list, SIG)
    obs_sd = replica_sd(obs_list, SIG)
    U_syn = np.array([Z * np.nanmedian(np.nanstd(syn_sd[s], axis=0, ddof=1)) for s in SIG])
    U_obs = np.array([Z * np.nanmedian(np.nanstd(obs_sd[s], axis=0, ddof=1)) if len(obs_list) >= 2 else np.nan for s in SIG])
    return dict(name=name, pts=pts, ring0=ring0, F0=F0, XMP=XMP, mask_list=mask_list,
                obs_list=obs_list, base_grid=base_grid, R_grid=R_grid, U_syn=U_syn,
                U_obs=U_obs, obs_ok=len(obs_list))


def interp_analyse(U, R):
    """在细网格上求全部可行区间（仅使用插值）；返回 dict(σ → 是否可行 等)。"""
    fu = PchipInterpolator(np.log(SIG), np.log(np.maximum(U, 1e-12)), extrapolate=False)
    fr = PchipInterpolator(np.log(SIG), np.log(np.maximum(R, 1e-12)), extrapolate=False)
    fine = np.exp(np.linspace(np.log(SIG[0]), np.log(SIG[-1]), NGRID))
    uf = np.exp(fu(np.log(fine)))
    rf = np.exp(fr(np.log(fine)))
    out = {}
    for e in EPS:
        for rho in RHOS:
            m = (uf <= e) & (rf >= rho)
            cand = []
            if m.any():
                i0 = int(np.argmax(rf[m]))
                idxs = np.where(m)[0]
                cand.append(float(fine[idxs[i0]]))
                # 可行区间端点
                edges = np.diff(m.astype(int))
                starts = np.where(edges == 1)[0] + 1
                ends = np.where(edges == -1)[0]
                if m[0]:
                    starts = np.r_[0, starts]
                if m[-1]:
                    ends = np.r_[ends, len(m) - 1]
                for st, en in zip(starts, ends):
                    cand += [float(fine[st]), float(fine[en])]
                    # 区间中点（严格位于可行集内部，用于直接验证）
                    cand.append(float(fine[(st + en) // 2]))
            out[(e, rho)] = dict(feas_c=bool(m.any()), cand=sorted(set(cand)))
    return out


def verify_worker(args):
    """在子进程内重建 grid，把候选带宽代回估计器直接计算 U、R。"""
    nm, item = args
    pdir = DATA / nm
    img, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    out_rows = []
    for ds in ("synthetic", "observer"):
        sigs = item["sigs"][ds]
        if not sigs:
            continue
        b_est = kappa_at(item["F0"], grid, item["ring0"], None, sigs)
        amp15, _ = amp_peaks(item["base_grid"][1.5])
        mask_list = item["mask_list"] if ds == "synthetic" else item["obs_list"]
        K = {sg: np.full((len(mask_list), len(item["pts"])), np.nan) for sg in sigs}
        for i, mp in enumerate(mask_list):
            try:
                rp = sdf.main_ring(sdf.extract_rings(mp, grid))
            except Exception:  # noqa: BLE001
                continue
            Fp = sdf.signed_edt(mp, grid)
            ks = kappa_at(Fp, grid, rp, item["pts"], sigs)
            for sg in sigs:
                K[sg][i] = ks[sg]
        for sg in sigs:
            sd = np.nanstd(K[sg], axis=0, ddof=1)
            u = Z * float(np.nanmedian(sd)) if np.isfinite(sd).any() else np.nan
            amp, pk = amp_peaks(b_est[sg])
            out_rows.append(dict(dataset=ds, patient=nm, sigma=sg, U=u, amp=amp,
                                 R=amp / amp15 if amp15 > 0 else np.nan, peaks=pk))
    return out_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from multiprocessing import Pool
    dirs = sorted(DATA.glob("patient*"))
    t0 = time.time()
    import pickle
    CACHE = ROOT / "runs" / "grid_final_cache" / "stage1.pkl"
    if CACHE.exists():
        with open(CACHE, "rb") as fh:
            res = pickle.load(fh)
        print("loaded stage1 cache", flush=True)
    else:
        with Pool(3) as pool:
            res = []
            for k, r in enumerate(pool.imap_unordered(run_one, dirs), 1):
                res.append(r)
                print(f"[{k}/{len(dirs)}] {time.time()-t0:.0f}s", flush=True)
        res = {r["name"]: r for r in res}
        CACHE.parent.mkdir(exist_ok=True)
        with open(CACHE, "wb") as fh:
            pickle.dump(res, fh)

    # 阶段 1：连续判定与候选
    pre = {}
    for nm, r in res.items():
        pre[nm] = {"synthetic": interp_analyse(r["U_syn"], r["R_grid"])}
        if r["obs_ok"] >= 2 and np.all(np.isfinite(r["U_obs"])):
            pre[nm]["observer"] = interp_analyse(r["U_obs"], r["R_grid"])
    # 汇总需要验证的 (dataset, patient, σ)
    need = {}
    for nm, r in res.items():
        for ds in ("synthetic", "observer"):
            if ds not in pre[nm]:
                continue
            s = set()
            for key, v in pre[nm][ds].items():
                s |= set(np.round(v["cand"], 4))
            # 加入 R*(ε) 连续最大点 σ*（可行集 {U≤ε} 内 R 最大处）
            U = r["U_syn"] if ds == "synthetic" else r["U_obs"]
            R = r["R_grid"]
            fu = PchipInterpolator(np.log(SIG), np.log(np.maximum(U, 1e-12)), extrapolate=False)
            fr = PchipInterpolator(np.log(SIG), np.log(np.maximum(R, 1e-12)), extrapolate=False)
            fine = np.exp(np.linspace(np.log(SIG[0]), np.log(SIG[-1]), NGRID))
            uf = np.exp(fu(np.log(fine))); rf = np.exp(fr(np.log(fine)))
            for e in EPS:
                mU = uf <= e
                if mU.any():
                    idxs = np.where(mU)[0]
                    s.add(round(float(fine[idxs[np.argmax(rf[idxs])]]), 4))
            need[(ds, nm)] = sorted(s)

    # 阶段 2：把候选带宽代回估计器直接计算（按患者并行，grid 在子进程内重建）
    items = []
    for nm, r in res.items():
        items.append((nm, dict(F0=r["F0"], ring0=r["ring0"], pts=r["pts"],
                               mask_list=r["mask_list"], obs_list=r["obs_list"],
                               base_grid=r["base_grid"],
                               sigs={"synthetic": need.get(("synthetic", nm), []),
                                     "observer": need.get(("observer", nm), []) if "observer" in pre[nm] else []})))
    vrows = []
    with Pool(3) as pool:
        for k, rr in enumerate(pool.imap_unordered(verify_worker, items), 1):
            vrows.extend(rr)
            if k % 10 == 0:
                print(f"verify [{k}/{len(items)}] {time.time()-t0:.0f}s", flush=True)
    vp = pd.DataFrame(vrows)
    vp.to_csv(OUT / "verify_points.csv", index=False)

    # 阶段 3：判定与分类
    vpidx = {(r.dataset, r.patient, round(r.sigma, 4)): r for r in vp.itertuples()}
    gcase, rstar = [], []
    for nm, r in res.items():
        for ds in ("synthetic", "observer"):
            if ds not in pre[nm] or not np.all(np.isfinite(np.where(ds == "synthetic", r["U_syn"], r["U_obs"]))):
                # 不可计算：计入分母
                for e in EPS:
                    for rho in RHOS:
                        gcase.append(dict(dataset=ds, patient=nm, eps=e, rho=rho, feas_d=False,
                                          feas_c=False, feas_verified=False, interp_only=False,
                                          cls="not_computable"))
                    rstar.append(dict(dataset=ds, patient=nm, eps=e, rstar_d=np.nan, rstar_c=np.nan,
                                      rstar_verified=np.nan, n_sigma=0))
                continue
            U = r["U_syn"] if ds == "synthetic" else r["U_obs"]
            R = r["R_grid"]
            p = pre[nm][ds]
            for e in EPS:
                ud = U <= e
                rstar_d = float(R[ud].max()) if ud.any() else np.nan
                # 候选处的直接值
                cand_info = []
                for rho in RHOS:
                    info = p[(e, rho)]
                    verified = False; best_r = np.nan; sv = np.nan
                    if info["feas_c"]:
                        for s in info["cand"]:
                            key = (ds, nm, round(s, 4))
                            rec = vpidx.get(key)
                            if rec is not None and np.isfinite(rec.U) and rec.U <= e and rec.R >= rho:
                                verified = True
                                if not np.isfinite(best_r) or rec.R > best_r:
                                    best_r, sv = rec.R, s
                    fd = bool((ud & (R >= rho)).any())
                    fc = info["feas_c"]
                    if fd and verified:
                        cls = "both"
                    elif fc and verified:
                        cls = "only_c"
                    elif fc and not verified:
                        cls = "interp_only"
                    elif fd and not fc:
                        cls = "only_d"
                    else:
                        cls = "neither"
                    gcase.append(dict(dataset=ds, patient=nm, eps=e, rho=rho, feas_d=fd,
                                      feas_c=fc, feas_verified=verified, interp_only=bool(fc and not verified),
                                      cls=cls, rstar_c=best_r if verified else np.nan))
                # R*(ε) 直接验证版：连续候选（可行集内 R 最大点），用直接值
                rstar_verified = np.nan
                # R*(ε)：可行集 {σ: U(σ)≤ε} 内 R 的最大值；连续版用同一细网格，
                # 直接验证版：把该最大点 σ* 代回估计器（候选集中已包含该 σ*，见 interp_analyse
                # 的 (ε, ρ=0.1) 分支之外，另行加入）
                fu = PchipInterpolator(np.log(SIG), np.log(np.maximum(U, 1e-12)), extrapolate=False)
                fr = PchipInterpolator(np.log(SIG), np.log(np.maximum(R, 1e-12)), extrapolate=False)
                fine = np.exp(np.linspace(np.log(SIG[0]), np.log(SIG[-1]), NGRID))
                uf = np.exp(fu(np.log(fine)))
                rf = np.exp(fr(np.log(fine)))
                mU = uf <= e
                rstar_c = np.nan
                rstar_verified = np.nan
                if mU.any():
                    idxs = np.where(mU)[0]
                    rstar_c = float(rf[idxs].max())
                # 直接验证版 R*(ε)：所有已直接计算的候选带宽中，满足 U≤ε 的最大 R
                cands_ds = [rec for (d2, n2, s2), rec in vpidx.items()
                            if d2 == ds and n2 == nm and np.isfinite(rec.U) and rec.U <= e]
                if cands_ds:
                    rstar_verified = float(max(rec.R for rec in cands_ds))
                rstar.append(dict(dataset=ds, patient=nm, eps=e, rstar_d=rstar_d,
                                  rstar_c=rstar_c, rstar_verified=rstar_verified,
                                  n_sigma=len(need.get((ds, nm), []))))
    gc = pd.DataFrame(gcase)
    gc.to_csv(OUT / "grid_case.csv", index=False)
    rs = pd.DataFrame(rstar)
    rs.to_csv(OUT / "rstar.csv", index=False)

    rng = np.random.default_rng(20261217)
    summ = []; n = 0
    for (ds, e, rho), g in gc.groupby(["dataset", "eps", "rho"], sort=False):
        nn = len(g)
        nd = int(g.feas_d.sum()); nc = int(g.feas_c.sum()); nv = int(g.feas_verified.sum())
        nio = int(g.interp_only.sum())
        cls = g.cls.value_counts().to_dict()
        d = g.feas_verified.values.astype(float) - g.feas_d.values.astype(float)
        idx = rng.integers(0, nn, size=(10000, nn))
        md = d[idx].mean(axis=1)
        dc = g.feas_c.values.astype(float) - g.feas_d.values.astype(float)
        mc = dc[idx].mean(axis=1)
        summ.append(dict(dataset=ds, eps=e, rho=rho, n=nn, n_feas_d=nd, n_feas_c=nc,
                         n_feas_verified=nv,
                         pct_d=100 * nd / nn, pct_c=100 * nc / nn,
                         pct_verified=100 * nv / nn,
                         diff_pp=100 * d.mean(), ci_lo_pp=100 * np.percentile(md, 2.5),
                         ci_hi_pp=100 * np.percentile(md, 97.5),
                         diff_c_pp=100 * dc.mean(), ci_c_lo=100 * np.percentile(mc, 2.5),
                         ci_c_hi=100 * np.percentile(mc, 97.5),
                         n_both=cls.get("both", 0), n_only_c=cls.get("only_c", 0),
                         n_interp_only=cls.get("interp_only", 0), n_only_d=cls.get("only_d", 0),
                         n_neither=cls.get("neither", 0), n_nc=cls.get("not_computable", 0)))
    sm = pd.DataFrame(summ)
    sm.to_csv(OUT / "grid_summary.csv", index=False)

    rr = []
    for (ds, e), g in rs.groupby(["dataset", "eps"], sort=False):
        vd = g.rstar_d.dropna(); vc = g.rstar_c.dropna(); vv = g.rstar_verified.dropna()
        def med_ci(v):
            if len(v) == 0:
                return np.nan, np.nan, np.nan
            bs = np.array([np.median(rng.choice(v.values, len(v))) for _ in range(4000)])
            return float(v.median()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        md, ld, hd = med_ci(vd); mc, lc, hc = med_ci(vc); mv, lv, hv = med_ci(vv)
        rr.append(dict(dataset=ds, eps=e, n=len(g), n_feas_d=int(g.rstar_d.notna().sum()),
                       n_feas_c=int(g.rstar_c.notna().sum()), n_verified=int(g.rstar_verified.notna().sum()),
                       rstar_d=md, rstar_d_lo=ld, rstar_d_hi=hd,
                       rstar_c=mc, rstar_c_lo=lc, rstar_c_hi=hc,
                       rstar_verified=mv, rstar_verified_lo=lv, rstar_verified_hi=hv))
    rout = pd.DataFrame(rr)
    rout.to_csv(OUT / "rstar_summary.csv", index=False)
    with pd.option_context("display.width", 240):
        txt = ["实验 A 定稿（ddof=1）", "", sm.round(1).to_string(index=False), "",
               rout.round(3).to_string(index=False)]
    (OUT / "summary.txt").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt[-60:]))
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "Experiment A final (grid + continuous + direct verification)",
         "sigmas": list(SIG), "eps": list(EPS), "rhos": list(RHOS), "z": Z,
         "sd": "ddof=1", "continuous": "PCHIP on log-log grid points, 4000 pts, all feasible intervals",
         "verification": "candidate sigma substituted back into estimator; direct U,R",
         "K_total": K_TOTAL, "xi": list(XI_LIB), "rms": RMS_INNER, "dice_gate": DICE_GATE},
        indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
