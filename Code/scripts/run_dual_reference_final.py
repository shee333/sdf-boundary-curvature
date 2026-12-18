#!/usr/bin/env python3
"""v10 双参考主表：三行（固定 1.5 mm、按 Γη 选尺、按 Γ0 选尺）与有效率。

输入：
  E1anchors_20261217_121409/anchors.parquet  逐锚点两种真值曲率、1.5 mm 估计
  E1common_20261217_064851/cases.csv         全部候选带宽下、共同支撑上的 MAE
  E1_20261216_054557/cases.csv               分割质量匹配所需的 dice、hd95

输出：runs/dual_ref_<stamp>/{summary.csv, pairs.csv, effective_rates.csv,
      selected_sigma_comparison.csv}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / f"dual_ref_{time.strftime('%Y%m%d_%H%M%S')}"
E1A = RUNS / "E1anchors_20261217_121409"
NBOOT = 20000


def boot_ratio(pairs, col, rng, nboot=NBOOT):
    gs = [g[col].values for _, g in pairs.groupby("cfg")]
    meds = np.empty(nboot)
    for b in range(nboot):
        idx = rng.integers(0, len(gs), len(gs))
        meds[b] = np.median(np.concatenate([gs[i] for i in idx]))
    obs = np.median(np.concatenate(gs))
    return float(obs), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def make_pairs(tab):
    rows = []
    for cfg, g in tab.groupby("cfg"):
        for l1, l2 in [(8, 4), (16, 8), (16, 4), (32, 16), (32, 8), (32, 4)]:
            a = g[g.wave == l1]
            b = g[g.wave == l2]
            if len(a) == 1 and len(b) == 1:
                ra, rb = a.iloc[0], b.iloc[0]
                if abs(ra.dice - rb.dice) <= 0.005 and abs(ra.hd95 - rb.hd95) <= 0.25:
                    rows.append(dict(cfg=cfg, ls=l1, ll=l2, dice_a=ra.dice, dice_b=rb.dice,
                                     fix_eta=rb.fix_eta / ra.fix_eta,
                                     fix_orig=rb.fix_orig / ra.fix_orig,
                                     be_eta=rb.be_eta / ra.be_eta,
                                     be_orig=rb.be_orig / ra.be_orig,
                                     bo_eta=rb.bo_eta / ra.bo_eta,
                                     bo_orig=rb.bo_orig / ra.bo_orig,
                                     v15_eta=rb.v15_eta / ra.v15_eta,
                                     v15_orig=rb.v15_orig / ra.v15_orig))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(E1A / "anchors.parquet")
    # 每观测在共同支撑与 1.5 mm 支撑上的 MAE
    rows = []
    for obs, g in a.groupby("observation"):
        gc = g[g.common]
        gv = g[g.valid_15]
        rows.append(dict(observation=obs,
                         n_common=int(gc.shape[0]), n_v15=int(gv.shape[0]), n_total=len(g),
                         fix_eta=float(np.mean(np.abs(gc.kappa_15 - gc.kappa_eta))),
                         fix_orig=float(np.mean(np.abs(gc.kappa_15 - gc.kappa0))),
                         v15_eta=float(np.mean(np.abs(gv.kappa_15 - gv.kappa_eta))),
                         v15_orig=float(np.mean(np.abs(gv.kappa_15 - gv.kappa0))),
                         mae_eta_common_full=float(np.mean(np.abs(gc.kappa_15 - gc.kappa_eta)))))
    fx = pd.DataFrame(rows)
    cm = pd.read_csv(RUNS / "E1common_20261217_064851" / "cases.csv")
    cm["cfg"] = cm.observation.map(lambda s: "|".join(p for p in s.split("|") if not p.startswith("lam")))
    idx = cm.set_index(["observation", "sigma"])
    sel_e = cm.loc[cm.groupby("observation").eta.idxmin()][["observation", "sigma"]]
    sel_o = cm.loc[cm.groupby("observation").original.idxmin()][["observation", "sigma"]]

    def picked(sel, col):
        return idx.loc[list(zip(sel.observation, sel.sigma)), col].set_axis(sel.observation.values)

    tab = pd.DataFrame({
        "observation": fx.observation,
        "fix_eta": fx.fix_eta.values, "fix_orig": fx.fix_orig.values,
        "v15_eta": fx.v15_eta.values, "v15_orig": fx.v15_orig.values,
        "be_eta": picked(sel_e, "eta").values, "be_orig": picked(sel_e, "original").values,
        "bo_eta": picked(sel_o, "eta").values, "bo_orig": picked(sel_o, "original").values,
        "sel_sigma_eta": sel_e.set_index("observation").sigma.values,
        "sel_sigma_orig": sel_o.set_index("observation").sigma.values,
    }).merge(fx[["observation", "n_common", "n_v15", "n_total"]], on="observation")
    parts = tab.observation.str.split("|", expand=True)
    tab["shape"] = parts[0]
    tab["A"] = parts[1].str.replace("A", "", regex=False).astype(float)
    tab["wave"] = tab.observation.str.extract(r"lam([0-9.]+)").astype(float)
    tab["h"] = tab.observation.str.extract(r"\|h([0-9.]+)\|").astype(float)
    tab["cfg"] = tab.observation.map(lambda s: "|".join(p for p in s.split("|") if not p.startswith("lam")))
    q = pd.read_csv(RUNS / "E1_20261216_054557" / "cases.csv")[["case_id", "dice", "hd95"]].drop_duplicates("case_id")
    tab = tab.merge(q, left_on="observation", right_on="case_id", how="left")
    # 与旧存档的一致性
    old = pd.read_csv(RUNS / "E1common_20261217_064851" / "cases.csv")
    old15 = old[np.isclose(old.sigma, 1.5)].set_index("observation")
    chk = tab.set_index("observation")
    d_eta = float(np.nanmax(np.abs(chk.fix_eta.reindex(old15.index) - old15.eta)))
    d_orig = float(np.nanmax(np.abs(chk.fix_orig.reindex(old15.index) - old15.original)))
    print(f"consistency vs E1common @1.5: max |diff| eta {d_eta:.2e}, orig {d_orig:.2e}")

    pairs = make_pairs(tab)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    rng = np.random.default_rng(20261217)
    summ = []
    labels = [("fixed 1.5 mm", "fix_eta", "fix_orig"),
              ("selected by Γη", "be_eta", "be_orig"),
              ("selected by Γ0", "bo_eta", "bo_orig"),
              ("fixed 1.5 mm (1.5-mm-valid anchors)", "v15_eta", "v15_orig")]
    for lab, ce, co in labels:
        for col, tgt, tag in [(ce, "eta", "Γη"), (co, "orig", "Γ0")]:
            m, lo, hi = boot_ratio(pairs, col, rng)
            fxd = float(pairs[col].median())
            summ.append(dict(row=lab, target=tag, ratio_median=float(np.median(pairs[col])),
                             n_pairs=len(pairs), n_cfg=pairs.cfg.nunique(),
                             block_ci_lo=lo, block_ci_hi=hi,
                             ratio_32_4=float(pairs[(pairs.ls == 32) & (pairs.ll == 4)][col].median())))
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "summary.csv", index=False)
    print(summ.round(3).to_string(index=False))

    # 斜率（36 组对数回归）
    sl = []
    for lab, ce, co in labels[:3]:
        for col, tag in [(ce, "Γη"), (co, "Γ0")]:
            g36 = tab.groupby(["shape", "A", "h", "wave"], as_index=False)[col].median()
            ss = []
            for _, g in g36.groupby(["shape", "A", "h"]):
                if len(g) >= 3:
                    ss.append(np.polyfit(np.log(g.wave.values), np.log(g[col].values), 1)[0])
            sl.append(dict(row=lab, target=tag, slope_median=float(np.median(ss)),
                           slope_min=float(np.min(ss)), slope_max=float(np.max(ss)),
                           n_groups=len(ss)))
    sl = pd.DataFrame(sl)
    sl.to_csv(OUT / "slopes.csv", index=False)
    print(sl.round(3).to_string(index=False))

    # 有效率：按波长、间距、曲率分位
    rate = a.groupby("observation").agg(common=("common", "sum"), v15=("valid_15", "sum"),
                                        n=("anchor", "size")).reset_index()
    rate["obs"] = rate.observation
    rate["wave"] = rate.observation.str.extract(r"lam([0-9.]+)").astype(float)
    rate["h"] = rate.observation.str.extract(r"\|h([0-9.]+)\|").astype(float)
    rate["shape"] = rate.observation.str.split("|").str[0]
    rows_r = []
    rows_r.append(dict(stratum="all", value="", n_obs=len(rate),
                       frac_common=rate.common.sum() / rate.n.sum(),
                       median_obs_frac=float((rate.common / rate.n).median()),
                       frac_v15=rate.v15.sum() / rate.n.sum()))
    for w, g in rate.groupby("wave"):
        rows_r.append(dict(stratum="wave", value=f"{w:g}", n_obs=len(g),
                           frac_common=g.common.sum() / g.n.sum(),
                           median_obs_frac=float((g.common / g.n).median()),
                           frac_v15=g.v15.sum() / g.n.sum()))
    for h, g in rate.groupby("h"):
        rows_r.append(dict(stratum="h", value=f"{h:g}", n_obs=len(g),
                           frac_common=g.common.sum() / g.n.sum(),
                           median_obs_frac=float((g.common / g.n).median()),
                           frac_v15=g.v15.sum() / g.n.sum()))
    # 曲率分位：按观测内 |κ_eta| 的四分位分箱
    a2 = a.copy()
    a2["absq"] = a2.groupby("observation").kappa_eta.transform(lambda s: pd.qcut(s.abs(), 4, labels=False, duplicates="drop"))
    for qv, g in a2.groupby("absq"):
        rows_r.append(dict(stratum="|kappa_eta| quantile", value=str(int(qv) + 1), n_obs=g.observation.nunique(),
                           frac_common=g.common.mean(), median_obs_frac=np.nan,
                           frac_v15=g.valid_15.mean()))
    eff = pd.DataFrame(rows_r)
    eff.to_csv(OUT / "effective_rates.csv", index=False)
    print(eff.round(3).to_string(index=False))

    # 选尺比较：按 Γη 与按 Γ0 选中的带宽
    s = tab.groupby("wave").agg(sig_eta=("sel_sigma_eta", "median"), sig_orig=("sel_sigma_orig", "median"),
                                frac_same=("sel_sigma_eta", lambda v: np.nan), n=("observation", "size")).reset_index()
    same = tab.assign(same=tab.sel_sigma_eta == tab.sel_sigma_orig).groupby("wave").same.mean().values
    s["frac_same"] = same
    s.to_csv(OUT / "selected_sigma_comparison.csv", index=False)
    print(s.round(2).to_string(index=False))
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "dual-reference main table (v10)",
         "anchors": E1A.name, "common_full": "E1common_20261217_064851/cases.csv",
         "consistency_max_abs_diff": {"eta": d_eta, "orig": d_orig},
         "bootstrap": "block by config, 20000 resamples, same resamples for both columns"},
        indent=1), encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
