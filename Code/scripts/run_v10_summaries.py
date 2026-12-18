#!/usr/bin/env python3
"""v10 汇总表：主结果、配对差、跨方法、解析回收、复验、气隙。

从各 run 存档重算成稿所需数字，输出 runs/v10_summaries_<stamp>/ 下的若干 CSV，
供正文表格与 audit_numbers 使用。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / f"v10_summaries_{time.strftime('%Y%m%d_%H%M%S')}"
HEAD = RUNS / "v10_headline_20261217_135506" / "patients.csv"
GRID = RUNS / "grid_final_20261217_132345"
ANAL = RUNS / "analytic_truth_20261217_123319" / "analytic_recovery.csv"
M100 = RUNS / "methods_acdc100_20261217_134414" / "curves.csv"


def boot_med(x, rng, n=5000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261217)
    h = pd.read_csv(HEAD)
    SIG = [1.5, 2, 3, 4, 6, 8]
    # 1. 主结果表
    rows = []
    for ds in ("synthetic", "observer"):
        g = h[(h.dataset == ds) & (h.ok == True)]  # noqa: E712
        n_tot = int((h.dataset == ds).sum())
        n_eval = len(g)
        for e in (0.005, 0.01, 0.02, 0.04):
            v = g[f"stab_{e:g}"].astype(float)
            fin = v[np.isfinite(v)]
            m, lo, hi = boot_med(fin.values, rng)
            disc = []
            for _, r in g.iterrows():
                us = np.array([r[f"U_{s:g}"] for s in SIG], float)
                ok = us <= e
                disc.append(SIG[int(np.argmax(ok))] if ok.any() else np.inf)
            disc = pd.Series(disc)
            rows.append(dict(dataset=ds, eps=e, n_included=n_tot, n_evaluable=n_eval,
                             n_reached=int(len(fin)), n_unreached=int(np.isinf(v).sum()),
                             n_not_computable=int(n_tot - n_eval),
                             median=m, q25=float(fin.quantile(.25)), q75=float(fin.quantile(.75)),
                             ci_lo=lo, ci_hi=hi,
                             discrete_median=float(disc[np.isfinite(disc)].median()) if np.isfinite(disc).any() else np.nan,
                             discrete_reached=int(np.isfinite(disc).sum())))
    T1 = pd.DataFrame(rows)
    T1.to_csv(OUT / "bandwidth_table.csv", index=False)
    print(T1.round(3).to_string(index=False))

    # 2. 自身带宽保留率 + 统一 4.6 mm 处（重新估计用 retention_exact 存档）
    re_ = pd.read_csv(RUNS / "retention_exact_20261217_064706" / "patients.csv")
    rows = []
    for col, tag in [("amp_ret_46", "统一 4.6 mm 幅度"), ("peak_ret_46", "统一 4.6 mm 峰数"),
                     ("amp_ret_self", "自身带宽幅度"), ("peak_ret_self", "自身带宽峰数")]:
        m, lo, hi = boot_med(re_[col].values, rng)
        rows.append(dict(item=tag, median=m, q25=float(re_[col].quantile(.25)),
                         q75=float(re_[col].quantile(.75)), ci_lo=lo, ci_hi=hi,
                         min=float(re_[col].min()), max=float(re_[col].max())))
    T2 = pd.DataFrame(rows)
    T2.to_csv(OUT / "retention_table.csv", index=False)
    print(T2.round(3).to_string(index=False))

    # 3. 合成 vs Otsu 配对（93 例交集，0.01）
    s = h[(h.dataset == "synthetic") & (h.ok == True)].set_index("patient")  # noqa: E712
    o = h[(h.dataset == "observer") & (h.ok == True)].set_index("patient")  # noqa: E712
    common = s.index.intersection(o.index)
    for e in (0.01,):
        a = s.loc[common, f"stab_{e:g}"].astype(float); b = o.loc[common, f"stab_{e:g}"].astype(float)
        both = np.isfinite(a) & np.isfinite(b)
        d = (b[both] - a[both]).values
        m, lo, hi = boot_med(d, rng)
        print(f"paired 0.01 both={int(both.sum())}: synth {a[both].median():.3f}, otsu {b[both].median():.3f}, "
              f"diff median {m:.3f} [{lo:.3f},{hi:.3f}], pos {int((d>0).sum())} neg {int((d<0).sum())} zero {int((d==0).sum())}; "
              f"unreached Otsu {int(np.isinf(b[both]).sum())}, synth {int(np.isinf(a[both]).sum())}")
        rows = [dict(eps=e, n=len(common), n_both_reached=int((np.isfinite(a) & np.isfinite(b)).sum()),
                     synth_median=float(a[both].median()), otsu_median=float(b[both].median()),
                     diff_median=m, diff_lo=lo, diff_hi=hi, n_pos=int((d>0).sum()),
                     n_neg=int((d<0).sum()), n_zero=int((d==0).sum()),
                     only_synth=int((np.isfinite(a) & np.isinf(b)).sum()),
                     only_otsu=int((np.isinf(a) & np.isfinite(b)).sum()))]
    pd.DataFrame(rows).to_csv(OUT / "paired_syn_otsu.csv", index=False)

    # 4. 解析回收（从 analytic_truth 选择最小达标参数）
    d = pd.read_csv(ANAL)
    d["reach_contain"] = d.U <= 0.01
    sel = d[d.reach_contain].sort_values("param").groupby(["shape", "h", "xi", "method"]).head(1)
    g = sel.groupby(["method", "shape"]).agg(n=("mae", "size"), mae=("mae", "median"),
        amp_ratio=("amp_ratio", "median"), peak_precision=("peak_precision", "median"),
        peak_recall=("peak_recall", "median"), peak_f1=("peak_f1", "median"),
        loc_err=("loc_err_mm", "median"), n_peaks=("n_peaks", "median"),
        n_peaks_true=("n_peaks_true", "median"), U_sel=("U", "median"), param_sel=("param", "median")).reset_index()
    g.to_csv(OUT / "analytic_selected.csv", index=False)
    print(g.round(3).to_string(index=False))
    # 未达标数：M1/M3/M4
    cov = d.groupby(["method"]).apply(lambda x: pd.Series({
        "n_cfg_method": x.groupby(["shape", "h", "xi"]).ngroups,
        "n_reached": int(x.groupby(["shape", "h", "xi"]).U.min().le(0.01).sum())}), include_groups=False).reset_index()
    cov.to_csv(OUT / "analytic_reach.csv", index=False)
    print(cov.to_string(index=False))
    # 圆伪峰表
    c = d[d["shape"] == "circle20"].groupby(["method", "param"]).agg(
        spurious_median=("n_peaks", "median"), spurious_mean=("n_peaks", "mean"),
        mae=("mae", "median"), U=("U", "median")).reset_index()
    c.to_csv(OUT / "circle_spurious.csv", index=False)
    # 峰距离敏感性：用不同 dmax 需要逐副本原始峰位置，本轮未存；此处仅报告 d0=5mm 与标注
    print("->", OUT)


if __name__ == "__main__":
    main()
