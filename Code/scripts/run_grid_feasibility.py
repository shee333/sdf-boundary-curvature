#!/usr/bin/env python3
"""实验 A（第一遍）：离散网格与连续插值的可行域判定。

对象：ACDC 主方法 M1，两条独立分析线
  synthetic ：合成扰动 24 份副本（scalemapstrat_20261216_113622；
              候选带宽按病例实际具备的档位取，最多 {1.5,2,3,4,6,8}）
  observer  ：Otsu 五个预平滑设置（Dice ≥ 0.70，93 例）
  observer_pilot：Otsu 全样本 100 例（未剔除低 Dice 设置），仅作敏感性

定义（任务单 三.实验A）：
  U_i(σ) = 1.96 × 患者内各锚点跨实现样本 SD 的中位数
  R_i(σ) = 原掩膜在 σ 下的曲率分位距 (P95−P5) ÷ 同掩膜 1.5 mm 的分位距
  S_i(ε,ρ) = {σ ∈ [1.5, 8] : U_i(σ) ≤ ε 且 R_i(σ) ≥ ρ}

离散判定只用该患者实际具备的候选网格；连续判定在 log σ 上对 log U、log R
作 PCHIP 插值，在 4000 点细网格上求全部可行区间，并取可行集内 R 的最大值
R*(ε) 及对应带宽（不假定 R 单调，也不把首次稳定带宽等同于最大保留点）。

输出：runs/grid_feasibility_<stamp>/{grid_pre.csv, rstar_pre.csv,
      candidates.csv, rstar_summary.csv, summary.txt}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / f"grid_feasibility_{time.strftime('%Y%m%d_%H%M%S')}"
SIG = np.array([1.5, 2.0, 3.0, 4.0, 6.0, 8.0])
EPS = (0.005, 0.01, 0.02, 0.04)
RHOS = (0.1, 0.2, 0.3, 0.5, 0.7)
Z = 1.959964
NGRID = 4000


def load_synthetic():
    a = pd.read_parquet(RUNS / "scalemapstrat_20261216_113622" / "anchors.parquet")
    med = a.groupby("patient")[[f"sd_all_{s:g}" for s in SIG]].median()
    med.columns = [f"sd_{s:g}" for s in SIG]
    return med


def load_observer_full():
    o = pd.read_csv(RUNS / "observers_20261216_101756" / "observers.csv")
    return o.set_index("patient")[[f"sd_{s:g}" for s in SIG]]


def load_observer_filt():
    o = pd.read_csv(RUNS / "observers_filt_20261216_114448" / "observers_filt.csv")
    o = o[~o["excluded"].astype(bool)].set_index("patient")
    return o[[f"sd_{s:g}" for s in SIG]]


def load_retention():
    r = pd.read_csv(RUNS / "retention_20261216_095300" / "patients.csv").set_index("patient")
    return r


def build_tables(sd):
    ret = load_retention()
    pats = sd.index.intersection(ret.index)
    U = Z * sd.loc[pats].astype(float)
    U.columns = [f"{s:g}" for s in SIG]
    R = pd.DataFrame({f"{s:g}": ret.loc[pats, f"amp_{s:g}"] / ret.loc[pats, "amp_1.5"]
                      for s in SIG}, index=pats)
    return U, R


def pchip_log(x, y):
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 3:
        return None
    return PchipInterpolator(np.log(x[ok]), np.log(y[ok]), extrapolate=False)


def analyse_line(name, U, R):
    rows, rs_rows, cands = [], [], []
    for pid in U.index:
        u = U.loc[pid].values.astype(float)
        r = R.loc[pid].values.astype(float)
        sig_av = SIG[np.isfinite(u) & np.isfinite(r) & (u > 0) & (r > 0)]
        u = u[np.isfinite(u) & np.isfinite(r) & (u > 0) & (r > 0)]
        r = r[np.isfinite(r)]
        # 注意：上面 r 的筛选需与 u 对齐
        u0 = U.loc[pid].values.astype(float); r0 = R.loc[pid].values.astype(float)
        okk = np.isfinite(u0) & np.isfinite(r0) & (u0 > 0) & (r0 > 0)
        sig_av, u, r = SIG[okk], u0[okk], r0[okk]
        fu = pchip_log(sig_av, u) if len(sig_av) >= 3 else None
        fr = pchip_log(sig_av, r) if len(sig_av) >= 3 else None
        if fu is None or fr is None:
            for e in EPS:
                for rho in RHOS:
                    rows.append(dict(dataset=name, patient=pid, eps=e, rho=rho,
                                     feas_d=False, feas_c=False, cls="not_computable"))
                rs_rows.append(dict(dataset=name, patient=pid, eps=e, rstar_d=np.nan,
                                    rstar_c=np.nan, sigma_c=np.nan, sigma_stab_c=np.nan))
            continue
        fine = np.exp(np.linspace(np.log(sig_av[0]), np.log(sig_av[-1]), NGRID))
        uf = np.exp(fu(np.log(fine)))
        rf = np.exp(fr(np.log(fine)))
        for e in EPS:
            ok_u_d = u <= e
            rstar_d = float(r[ok_u_d].max()) if ok_u_d.any() else np.nan
            ok_u_c = uf <= e
            if ok_u_c.any():
                idxs = np.where(ok_u_c)[0]
                rstar_c = float(rf[idxs].max())
                sigma_c = float(fine[idxs[np.argmax(rf[idxs])]])
                sigma_stab_c = float(fine[np.argmax(ok_u_c)])
            else:
                rstar_c = sigma_c = sigma_stab_c = np.nan
            rs_rows.append(dict(dataset=name, patient=pid, eps=e,
                                rstar_d=rstar_d, rstar_c=rstar_c,
                                sigma_c=sigma_c, sigma_stab_c=sigma_stab_c,
                                n_sigma=len(sig_av)))
            if np.isfinite(sigma_c):
                cands.append(dict(dataset=name, patient=pid, eps=e, sigma=round(sigma_c, 4), kind="rstar"))
            if np.isfinite(sigma_stab_c):
                cands.append(dict(dataset=name, patient=pid, eps=e, sigma=round(sigma_stab_c, 4), kind="stab"))
            for rho in RHOS:
                fd = bool((ok_u_d & (r >= rho)).any())
                fm = ok_u_c & (rf >= rho)
                fc = bool(fm.any())
                cls = ("both" if fd and fc else "only_c" if fc else "only_d" if fd else "neither")
                rows.append(dict(dataset=name, patient=pid, eps=e, rho=rho,
                                 feas_d=fd, feas_c=fc, cls=cls))
    return (pd.DataFrame(rows), pd.DataFrame(rs_rows),
            pd.DataFrame(cands).drop_duplicates() if cands else pd.DataFrame())


def boot_ci(x, rng, n=10000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = np.median(x[idx], axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lines = {"synthetic": load_synthetic(), "observer": load_observer_filt(),
             "observer_pilot": load_observer_full()}
    all_pre, all_rs, all_cd = [], [], []
    for name, sd in lines.items():
        U, R = build_tables(sd)
        pre, rs, cd = analyse_line(name, U, R)
        all_pre.append(pre); all_rs.append(rs)
        if len(cd):
            all_cd.append(cd)
        print(f"{name}: n={len(U)}", flush=True)
    pre = pd.concat(all_pre, ignore_index=True)
    rs = pd.concat(all_rs, ignore_index=True)
    cd = pd.concat(all_cd, ignore_index=True)
    pre.to_csv(OUT / "grid_pre.csv", index=False)
    rs.to_csv(OUT / "rstar_pre.csv", index=False)
    cd.to_csv(OUT / "candidates.csv", index=False)

    rng = np.random.default_rng(20261217)
    summ = []
    for (name, e, rho), g in pre.groupby(["dataset", "eps", "rho"], sort=False):
        n = len(g)
        nd = int(g.feas_d.sum()); nc = int(g.feas_c.sum())
        cls = g.cls.value_counts().to_dict()
        d = g.feas_c.values.astype(float) - g.feas_d.values.astype(float)
        idx = rng.integers(0, n, size=(10000, n))
        md = d[idx].mean(axis=1)
        summ.append(dict(dataset=name, eps=e, rho=rho, n=n, n_feas_d=nd, n_feas_c=nc,
                         pct_d=100 * nd / n, pct_c=100 * nc / n,
                         diff_pp=100 * d.mean(), ci_lo_pp=100 * np.percentile(md, 2.5),
                         ci_hi_pp=100 * np.percentile(md, 97.5),
                         n_both=cls.get("both", 0), n_only_c=cls.get("only_c", 0),
                         n_only_d=cls.get("only_d", 0), n_neither=cls.get("neither", 0)))
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "grid_summary.csv", index=False)

    rs_rows = []
    for (name, e), g in rs.groupby(["dataset", "eps"], sort=False):
        vd = g.rstar_d.dropna(); vc = g.rstar_c.dropna()
        lo, hi = boot_ci(vc.values, rng)
        rs_rows.append(dict(dataset=name, eps=e, n=len(g), n_feas_d=len(vd), n_feas_c=len(vc),
                            rstar_d_median=float(vd.median()) if len(vd) else np.nan,
                            rstar_d_q25=float(vd.quantile(.25)) if len(vd) else np.nan,
                            rstar_d_q75=float(vd.quantile(.75)) if len(vd) else np.nan,
                            rstar_c_median=float(vc.median()) if len(vc) else np.nan,
                            rstar_c_q25=float(vc.quantile(.25)) if len(vc) else np.nan,
                            rstar_c_q75=float(vc.quantile(.75)) if len(vc) else np.nan,
                            rstar_c_ci_lo=lo, rstar_c_ci_hi=hi))
    rs_out = pd.DataFrame(rs_rows)
    rs_out.to_csv(OUT / "rstar_summary.csv", index=False)

    with pd.option_context("display.width", 220):
        txt = ["实验 A 第一遍：离散网格 vs 连续插值", "", summ.round(1).to_string(index=False), "",
               rs_out.round(3).to_string(index=False)]
    (OUT / "summary.txt").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt))
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "Experiment A grid feasibility pass 1",
         "sigmas": list(SIG), "eps": list(EPS), "rhos": list(RHOS), "z": Z,
         "continuous": "PCHIP on log sigma vs log U and log R, 4000-point grid, all feasible intervals",
         "Rstar": "max R over {sigma: U<=eps}; discrete over candidate grid vs continuous over fine grid"},
        indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
