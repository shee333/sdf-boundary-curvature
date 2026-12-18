#!/usr/bin/env python3
"""把 v10 图件所需数据表导出到各图件包的 code/ 目录。"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
FIG = ROOT.parent / "figures"

def main():
    # ---- 双参考图（fig-dual-reference）
    b = FIG / "fig-dual-reference" / "code"; b.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(RUNS / "E1anchors_20261217_121409" / "anchors.parquet")
    c = a[a.common & a.kappa_15.notna()].copy()
    c["e_eta"] = (c.kappa_15 - c.kappa_eta).abs()
    c["e_orig"] = (c.kappa_15 - c.kappa0).abs()
    c["wave"] = c.observation.str.extract(r"lam([0-9.]+)").astype(float)
    g = c.groupby(["observation", "wave"])[["e_eta", "e_orig"]].mean().reset_index()
    g["shape"] = g.observation.str.split("|").str[0]
    g["A"] = g.observation.str.extract(r"A([0-9.]+)").astype(float)
    g["h"] = g.observation.str.extract(r"\|h([0-9.]+)\|").astype(float)
    g.to_csv(b / "fixed15_common.csv", index=False)
    pairs = pd.read_csv(RUNS / "dual_ref_20261217_122216" / "pairs.csv")
    pairs.to_csv(b / "pairs.csv", index=False)
    summ = pd.read_csv(RUNS / "dual_ref_20261217_122216" / "summary.csv")
    summ.to_csv(b / "summary.csv", index=False)
    eff = pd.read_csv(RUNS / "dual_ref_20261217_122216" / "effective_rates.csv")
    eff.to_csv(b / "effective_rates.csv", index=False)
    e1 = pd.read_csv(RUNS / "E1_20261216_054557" / "cases.csv")
    e1 = e1[e1.sigma == 0].groupby(["case_id", "shape", "A", "lambda_target", "h"]).agg(
        dice=("dice", "mean"), hd95=("hd95", "mean"), assd=("assd", "mean")).reset_index()
    e1.to_csv(b / "mask_quality.csv", index=False)
    print("dual-reference data", len(g), len(pairs))

    # ---- 网格可行域图（fig-grid-feasibility）
    b = FIG / "fig-grid-feasibility" / "code"; b.mkdir(parents=True, exist_ok=True)
    gs = pd.read_csv(RUNS / "grid_final_20261217_132345" / "grid_summary.csv")
    rs = pd.read_csv(RUNS / "grid_final_20261217_132345" / "rstar_summary.csv")
    gs.to_csv(b / "grid_summary.csv", index=False)
    rs.to_csv(b / "rstar_summary.csv", index=False)
    gc = pd.read_csv(RUNS / "grid_final_20261217_132345" / "grid_case.csv")
    gc.to_csv(b / "grid_case.csv", index=False)
    print("grid data", len(gs))

    # ---- 解析回收图（fig-analytic-recovery）
    b = FIG / "fig-analytic-recovery" / "code"; b.mkdir(parents=True, exist_ok=True)
    ar = pd.read_csv(RUNS / "analytic_truth_20261217_123319" / "analytic_recovery.csv")
    ar.to_csv(b / "analytic_recovery.csv", index=False)
    ar25 = pd.read_csv(RUNS / "analytic_truth_20261217_142501_d2.5" / "analytic_recovery.csv")
    ar25.to_csv(b / "analytic_recovery_d2.5.csv", index=False)
    print("analytic data", len(ar))

    # ---- 跨方法图（fig-cross-method）
    b = FIG / "fig-cross-method" / "code"; b.mkdir(parents=True, exist_ok=True)
    m100 = pd.read_csv(RUNS / "methods_acdc100_20261217_134414" / "curves.csv")
    m100.to_csv(b / "curves100.csv", index=False)
    sel = pd.read_csv(RUNS / "v10_methods_compare_20261217_140035" / "selected.csv")
    sel.to_csv(b / "selected100.csv", index=False)
    ho = pd.read_csv(RUNS / "replica_holdout_20261217_141348" / "patients.csv")
    ho.to_csv(b / "holdout.csv", index=False)
    print("methods data", len(m100), len(ho))

    # ---- 主结果图（fig-measurement-floor）：ddof=1 新数据
    b = FIG / "fig-measurement-floor" / "code"
    h = pd.read_csv(RUNS / "v10_headline_20261217_135506" / "patients.csv")
    sig = [1.5, 2, 3, 4, 6, 8]
    # 患者中位 SD 曲线（由于 U=1.96*SD，这里 U 不是 SD；用 U/1.96 还原）
    rows = []
    for _, r in h[(h.dataset == "synthetic") & (h.ok == True)].iterrows():
        d = {"patient": r.patient}
        for s in sig:
            d[f"{s:g}"] = r[f"U_{s:g}"] / 1.959964
        rows.append(d)
    pd.DataFrame(rows).to_csv(b / "sd_patients_v10.csv", index=False)
    bt = pd.read_csv(RUNS / "v10_summaries_20261217_141452" / "bandwidth_table.csv")
    bt.to_csv(b / "bandwidth_v10.csv", index=False)
    print("floor data", len(rows))

    # ---- 保留率图（fig-retention-at-bandwidth）：沿用 retention_exact，更新文字即可
    print("done")


if __name__ == "__main__":
    main()
