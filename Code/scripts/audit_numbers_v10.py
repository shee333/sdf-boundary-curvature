#!/usr/bin/env python3
"""v10 审计脚本：把正文与补充材料中的关键数字从 Code/runs/ 存档复算一遍。

只用存档中的 CSV/parquet，不重新做实验。输出写到 Code/runs/AUDIT_20261217_v10.txt。

运行：python3 Code/scripts/audit_numbers_v10.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "Code" / "runs"
OUT = RUNS / "AUDIT_20261217_v10.txt"


class Tee:
    def __init__(self, path):
        self.f = path.open("w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()


def sec(title):
    print("=" * 78)
    print(title)


def main():
    sys.stdout = Tee(OUT)
    print("v10 审计（2026-12-17）——全部数字由 Code/runs/ 存档复算")

    # ---------------------------------------------------------------- 1
    sec("1. 双参考主表（dual_ref_20261217_122216 / v10_pairdiff_20261217_151820）")
    s = pd.read_csv(RUNS / "dual_ref_20261217_122216" / "summary.csv")
    for _, r in s.iterrows():
        print(f"{r['row']:<40s} {r['target']:<4s} {r['ratio_median']:.3f} "
              f"({r['block_ci_lo']:.3f}–{r['block_ci_hi']:.3f})  n_pairs={int(r.n_pairs)} n_cfg={int(r.n_cfg)}")
    sl = pd.read_csv(RUNS / "dual_ref_20261217_122216" / "slopes.csv")
    print("\n斜率（36 组对数线性拟合）")
    for _, r in sl.iterrows():
        print(f"  {r['row']:<40s} {r['target']:<4s} {r['slope_median']:.3f} "
              f"[{r['slope_min']:.2f}, {r['slope_max']:.2f}]")
    er = pd.read_csv(RUNS / "dual_ref_20261217_122216" / "effective_rates.csv")
    print("\n共同支撑有效率（合并 / 观测中位 / 1.5 mm 有效）")
    for _, r in er.iterrows():
        print(f"  {r['stratum']:<18s} {str(r['value']):<6s} n={int(r.n_obs):5d} "
              f"{r['frac_common']:.4f} {r['median_obs_frac'] if pd.notna(r['median_obs_frac']) else float('nan'):.4f} "
              f"{r['frac_v15']:.4f}")
    ss = pd.read_csv(RUNS / "dual_ref_20261217_122216" / "selected_sigma_comparison.csv")
    print("\n选中带宽（按波长）")
    for _, r in ss.iterrows():
        print(f"  λ={r['wave']:>4.0f}  Γη={r['sig_eta']:g}  Γ0={r['sig_orig']:g}  "
              f"相同比例={100*r['frac_same']:.1f}%  n={int(r.n)}")
    pd_ = pd.read_csv(RUNS / "v10_pairdiff_20261217_151820" / "summary.csv")
    print("\n两列差值（同一批配置重抽）")
    for _, r in pd_.iterrows():
        print(f"  {r['row']:<40s} {r['diff_median']:.3f} ({r['ci_lo']:.3f}–{r['ci_hi']:.3f})")

    # ---------------------------------------------------------------- 1b
    sec("1b. E1 频率实验（E1_20261216_054557）：MAE 范围与圆掩膜 Dice 极差")
    e1 = pd.read_csv(RUNS / "E1_20261216_054557" / "cases.csv")
    best = e1.sort_values("mae").groupby("case_id", as_index=False).first()
    g = best[best.h == 1.0]
    for lam in (4.0, 32.0):
        v = g[g.lambda_target == lam].mae
        print(f"  h=1 lambda={lam:>4.0f}: min {v.min():.4f}  max {v.max():.4f}  median {v.median():.4f}")
    c = best[(best["shape"] == "circle20") & (best.A == 0.5) & (best.h == 1.0)]
    ce = c.pivot_table(index=["phase_x", "phase_y", "psi"], columns="lambda_target",
                       values=["mae", "dice"])
    rr = ce["mae"][4.0] / ce["mae"][32.0]
    dspread = c.groupby("lambda_target").dice.mean().max() - c.groupby("lambda_target").dice.mean().min()
    print(f"  circle A=0.5 h=1: Dice spread across wavelengths {dspread:.4f}; "
          f"ratio 4/32 per phase min {rr.min():.1f} median {rr.median():.1f} max {rr.max():.1f}")

    # ---------------------------------------------------------------- 2
    sec("2. ACDC 稳定带宽与保留率（v10_headline_20261217_135506, ddof=1）")
    h = pd.read_csv(RUNS / "v10_headline_20261217_135506" / "patients.csv")
    for ds in ("synthetic", "observer"):
        g = h[(h.dataset == ds) & (h.ok == True)]  # noqa: E712
        print(f"\n{ds}: evaluated {len(g)} of {int((h.dataset == ds).sum())}")
        for e in (0.005, 0.01, 0.02, 0.04):
            v = g[f"stab_{e:g}"].astype(float)
            fin = v[np.isfinite(v)]
            disc = []
            for _, r in g.iterrows():
                us = np.array([r[f"U_{x:g}"] for x in (1.5, 2, 3, 4, 6, 8)], float)
                ok = us <= e
                disc.append((1.5, 2, 3, 4, 6, 8)[int(np.argmax(ok))] if ok.any() else np.inf)
            disc = pd.Series(disc)
            print(f"  eps={e:<6g} n={len(fin):3d} median={fin.median():.3f} "
                  f"IQR={fin.quantile(.25):.2f}-{fin.quantile(.75):.2f} "
                  f"reached={len(fin)} unreached={int(np.isinf(v).sum())} "
                  f"discrete={disc[np.isfinite(disc)].median():g} discrete_reached={int(np.isfinite(disc).sum())}")
        a = g["amp_ret_self_0.01"].astype(float)
        p = g["pk_ret_self_0.01"].astype(float)
        print(f"  self-band 0.01: amp {a.median():.4f} [{a.quantile(.25):.4f},{a.quantile(.75):.4f}]  "
              f"peak {p.median():.4f} [{p.quantile(.25):.4f},{p.quantile(.75):.4f}]")
        print(f"  U(1.5,2,3,4,6,8) medians: " +
              " ".join(f"{g[f'U_{x:g}'].astype(float).median():.4f}" for x in (1.5, 2, 3, 4, 6, 8)))
        print(f"  median SD at 1.5 = {g['U_1.5'].median()/1.96:.4f}, at 2 = {g['U_2'].median()/1.96:.4f}")
    u = pd.read_csv(RUNS / "retention_uniform_v10_20261217_150740" / "patients.csv")
    print(f"\nuniform 4.65 mm: amp {u['amp_ret'].median():.4f} "
          f"peak {u['pk_ret'].median():.4f}  (n={len(u)})")

    # ---------------------------------------------------------------- 3
    sec("3. 实验 A 网格（grid_final_20261217_132345）")
    gs = pd.read_csv(RUNS / "grid_final_20261217_132345" / "grid_summary.csv")
    for _, r in gs.iterrows():
        if int(r.n_feas_d) > 0 or int(r.n_feas_c) > 0:
            print(f"  {r.dataset:<9s} eps={r.eps:<5g} rho={r.rho:<4g} n={int(r.n)} "
                  f"d={int(r.n_feas_d):3d}({r.pct_d:5.1f}%) c={int(r.n_feas_c):3d} v={int(r.n_feas_verified):3d} "
                  f"diff={r.diff_pp:4.1f} [{r.ci_lo_pp:.0f},{r.ci_hi_pp:.0f}] "
                  f"both={int(r.n_both)} only_c={int(r.n_only_c)} interp_only={int(r.n_interp_only)} "
                  f"only_d={int(r.n_only_d)} neither={int(r.n_neither)} nc={int(r.n_nc)}")
    print("only_d 总数:", int(gs.n_only_d.sum()))
    rs = pd.read_csv(RUNS / "grid_final_20261217_132345" / "rstar_summary.csv")
    for _, r in rs.iterrows():
        print(f"  R* {r.dataset:<9s} eps={r.eps:<5g} d={r.rstar_d:.3f} c={r.rstar_c:.3f} "
              f"v={r.rstar_verified:.3f} ({r.rstar_verified_lo:.3f}-{r.rstar_verified_hi:.3f})")

    # ---------------------------------------------------------------- 4
    sec("4. 解析真值（analytic_truth_20261217_145536_all4）")
    for tag, path in [("D0=5 mm", "analytic_truth_20261217_145536_all4"),
                      ("D0=2.5 mm", "analytic_truth_20261217_145536_all4_d2.5")]:
        d = pd.read_csv(RUNS / path / "analytic_recovery.csv")
        ncfg = d.groupby(["shape", "h", "xi"]).ngroups
        print(f"\n{tag}: rows={len(d)} configs={ncfg}")
        for m in ("M1", "M3", "M4"):
            sub = d[d.method == m]
            cov = sub.groupby(["shape", "h", "xi"]).U.min().le(0.01).sum()
            print(f"  {m}: reached U<=0.01 {int(cov)}/{ncfg}; min U across all params "
                  f"{sub.U.min():.4f}; reached at 0.02 "
                  f"{int(sub.groupby(['shape','h','xi']).U.min().le(0.02).sum())}")
            ok = sub[sub.U <= 0.01]
            if len(ok):
                sel = ok.sort_values("param").groupby(["shape", "h", "xi"]).head(1)
                sel = sel[sel["shape"] != "circle20"]
                print(f"     selected non-circle n={len(sel)}: MAE {sel.mae.median():.4f} amp "
                      f"{sel.amp_ratio.median():.2f} prec {sel.peak_precision.median():.2f} "
                      f"rec {sel.peak_recall.median():.2f} F1 {sel.peak_f1.median():.2f} "
                      f"loc {sel.loc_err_mm.median():.2f} peaks {sel.n_peaks.median():.2f} "
                      f"param {sel.param.median():g}")
            switch = 0
            for k, g in sub.groupby(["shape", "h", "xi"]):
                gp = g.set_index("param").U
                if 8.0 in gp.index and 6.0 in gp.index and gp.loc[8.0] > gp.loc[6.0]:
                    switch += 1
            print(f"     U(8 mm) > U(6 mm) in {switch}/{ncfg} configs")
        circ = d[d["shape"] == "circle20"]
        for m in ("M1", "M3", "M4"):
            sub = circ[circ.method == m]
            ok = sub[sub.U <= 0.01]
            if len(ok):
                sel = ok.sort_values("param").groupby(["h", "xi"]).head(1)
                print(f"  circle {m} selected spurious median {sel.n_peaks.median():.2f} "
                      f"(at 8 mm: {sub[sub.param==8.0].n_peaks.median():.2f})")
            else:
                print(f"  circle {m} no U<=0.01 config; spurious median over params "
                      f"{sub.n_peaks.median():.2f} range {sub.groupby('param').n_peaks.median().min():.1f}–"
                      f"{sub.groupby('param').n_peaks.median().max():.1f}")
        # 0.02 selected for M4
        m4 = d[(d.method == "M4") & (d.U <= 0.02)]
        if len(m4):
            sel = m4.sort_values("param").groupby(["shape", "h", "xi"]).head(1)
            sel = sel[sel["shape"] != "circle20"]
            print(f"  M4 at 0.02 non-circle n={len(sel)}: MAE {sel.mae.median():.4f} amp "
                  f"{sel.amp_ratio.median():.2f} prec {sel.peak_precision.median():.2f} "
                  f"rec {sel.peak_recall.median():.2f} F1 {sel.peak_f1.median():.2f} "
                  f"loc {sel.loc_err_mm.median():.2f} peaks {sel.n_peaks.median():.2f}")
        # correlations over non-circle rows
        nc = d[d["shape"] != "circle20"]
        print("  Spearman amp_ratio~mae all:", round(nc[["amp_ratio", "mae"]].corr("spearman").iloc[0, 1], 3),
              " F1~mae:", round(nc[["peak_f1", "mae"]].corr("spearman").iloc[0, 1], 3))
        for m in ("M1", "M3", "M4"):
            sm = nc[nc.method == m]
            print(f"    {m}: amp~mae {sm[['amp_ratio','mae']].corr('spearman').iloc[0,1]:.2f} "
                  f"F1~mae {sm[['peak_f1','mae']].corr('spearman').iloc[0,1]:.2f}")

    # ---------------------------------------------------------------- 5
    sec("5. 跨方法 100 例（v10_methods_compare_20261217_140035 / methods_acdc100）")
    sel = pd.read_csv(RUNS / "v10_methods_compare_20261217_140035" / "selected.csv")
    for m in ("M1", "M3"):
        for e in (0.005, 0.01, 0.02, 0.04):
            g = sel[(sel.method == m) & (sel.eps == e)]
            r = g[g.reached == True]  # noqa: E712
            print(f"  {m} eps={e:<6g} reached {len(r):3d}/100 param {r.param.median():g} "
                  f"amp_abs {r.amp_abs.median():.4f} amp_ret {r.amp_ret.median():.3f} "
                  f"peaks {r.peaks.median():g} peak_ret {r.peak_ret.median():.3f}")
    a = sel[(sel.method == "M1") & (sel.eps == 0.01) & (sel.reached == True)].set_index("patient")  # noqa: E712
    b = sel[(sel.method == "M3") & (sel.eps == 0.01) & (sel.reached == True)].set_index("patient")  # noqa: E712
    ix = a.index.intersection(b.index)
    print(f"  paired n={len(ix)} amp_abs diff {(a.loc[ix,'amp_abs']-b.loc[ix,'amp_abs']).median():.4f} "
          f"amp_ret diff {(a.loc[ix,'amp_ret']-b.loc[ix,'amp_ret']).median():.4f} "
          f"peaks diff {(a.loc[ix,'peaks']-b.loc[ix,'peaks']).median():g} "
          f"peak_ret diff {(a.loc[ix,'peak_ret']-b.loc[ix,'peak_ret']).median():.3f}")

    # ---------------------------------------------------------------- 6
    sec("6. 独立副本复验（replica_holdout_20261217_141348, 20 例）")
    hp = pd.read_csv(RUNS / "replica_holdout_20261217_141348" / "patients.csv")
    for m in ("M1", "M3"):
        for e in (0.01, 0.02, 0.04):
            g = hp[(hp.method == m) & (np.isclose(hp.eps, e))]
            print(f"  {m} eps={e:<5g} n={len(g)} sel_reached={int(g.reached_select.sum())} "
                  f"verify2={int(g.verify2.sum())} verify3={int(g.verify3.sum())} "
                  f"sigma={g.sigma_sel.median():.2f} U2={g.U2.median():.4f} U3={g.U3.median():.4f} "
                  f"amp_ret={g.amp_ret.median():.3f} peak_ret={g.peak_ret.median():.3f}")

    # ---------------------------------------------------------------- 7
    sec("7. Otsu 分母（otsu_denominators_20261217_123852 / head line）")
    ly = pd.read_csv(RUNS / "otsu_denominators_20261217_123852" / "layers.csv")
    print("rows", len(ly), "cols", len(ly.columns))
    print(ly.columns.tolist())
    for c in [c for c in ly.columns if "included" in c or "meas_valid" in c]:
        print(f"  {c}: {int(ly[c].astype(bool).sum())}")
    for c in [c for c in ly.columns if "reached_0.01" in c]:
        print(f"  {c}: {int(ly[c].astype(bool).sum())}")
    syn = h[(h.dataset == "synthetic") & (h.ok == True)].set_index("patient")["stab_0.01"]  # noqa: E712
    ots = h[(h.dataset == "observer") & (h.ok == True)].set_index("patient")["stab_0.01"]  # noqa: E712
    print(f"  headline: syn reached {int(np.isfinite(syn).sum())}/100; otsu evaluated "
          f"{len(ots)} reached {int(np.isfinite(ots).sum())} unreached {int(np.isinf(ots).sum())}")
    both = syn.index.intersection(ots.index)
    d = (ots.loc[both] - syn.loc[both]).dropna()
    dl = d[np.isfinite(d)]
    print(f"  paired common-evaluable n={len(dl)}: synth {syn.loc[dl.index].median():.3f} otsu "
          f"{ots.loc[dl.index].median():.3f} diff {dl.median():.3f} pos={int((dl>0).sum())} "
          f"neg={int((dl<0).sum())} zero={int((dl==0).sum())}")
    only_syn = int((np.isfinite(syn.loc[both]) & np.isinf(ots.loc[both])).sum())
    only_ots = int((np.isinf(syn.loc[both]) & np.isfinite(ots.loc[both])).sum())
    print(f"  only synth reached {only_syn}, only otsu {only_ots}")
    inter = set(syn[np.isfinite(syn)].index) & set(ots[np.isfinite(ots)].index)
    print(f"  intersection of reached sets (headline) = {len(inter)}")

    # ---------------------------------------------------------------- 8
    sec("8. 等副本数分层（scalemap_xi24v2_20261217_143029）")
    sx = pd.read_csv(RUNS / "scalemap_xi24v2_20261217_143029" / "summary_xi.csv")
    print(sx.round(3).to_string(index=False))

    # ---------------------------------------------------------------- 9
    sec("9. 解析横评 96 配置（methods_analytic_20261217_104801）")
    ma = pd.read_csv(RUNS / "methods_analytic_20261217_104801" / "best_per_case.csv")
    pv = ma.pivot_table(index="method", columns="lambda_target", values="mae", aggfunc="median")
    print(pv.round(4).to_string())
    for m in ("M0", "M1", "M2", "M3", "M4", "M5"):
        sub = ma[ma.method == m]
        slp = np.polyfit(np.log10(sub.lambda_target), np.log10(sub.mae), 1)[0]
        print(f"  {m}: slope(pooled over best-per-case rows) {slp:.2f}  valid {sub.valid_frac.median():.3f} "
              f"time {sub.time_s.median()*1000:.1f} ms  n={len(sub)}")

    # ---------------------------------------------------------------- 10
    sec("10. 肾脏示例（qubiq_kidney_rot_20261217_064318）")
    qc = pd.read_csv(RUNS / "qubiq_kidney_rot_20261217_064318" / "cases.csv")
    print(qc.columns.tolist())
    print(qc.head(3).to_string())
    ql = pd.read_csv(RUNS / "qubiq_kidney_rot_20261217_064318" / "levels.csv")
    print(ql.columns.tolist()); print(ql.head(3).to_string())

    # ---------------------------------------------------------------- 11
    sec("11. 多层（multislice_20261216_103546）")
    ms = pd.read_csv(RUNS / "multislice_20261216_103546" / "slices.csv")
    for sl_ in ("basal", "mid", "apical"):
        g = ms[ms.slice == sl_]
        for e in (0.01, 0.02):
            v = g[f"stab_{e:g}"].astype(float)
            fin = v[np.isfinite(v)]
            print(f"  {sl_:<7s} eps={e:<5g} n={len(g)} reached={len(fin)} median={fin.median():.2f}")

    # ---------------------------------------------------------------- 12
    sec("12. 单次扰动（E3pilot_20261216_094653）")
    e3 = pd.read_csv(RUNS / "E3pilot_20261216_094653" / "cases.csv")
    e3 = e3[e3.ok == True]  # noqa: E712
    print(f"  rows={len(e3)} patients={e3.patient.nunique()} Dice median={e3.dice.median():.4f} "
          f"HD95 median={e3.hd95.median():.2f}")
    for sg in (1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        g = e3[np.isclose(e3.sigma, sg)].dropna(subset=["dk_median_abs"])
        dk = g.dk_median_abs.median(); k = g.kappa_median_abs.median()
        print(f"  sigma={sg:<4g} n={len(g)} |dk|={dk:.4f} p90={g.dk_p90_abs.median():.4f} "
              f"|k|={k:.4f} ratio={dk/k:.2f}")

    print("\n审计完成 ->", OUT)


if __name__ == "__main__":
    main()
