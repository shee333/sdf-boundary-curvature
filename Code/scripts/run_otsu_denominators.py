#!/usr/bin/env python3
"""Otsu 分母四层与集合交并：纳入、测量有效、稳定达标、联合达标。

用病例 ID 明确每一层的集合，并分别给出全样本（100 例）与交集结果。
数据来自 observers_20261216_101756（全样本 5 档）、
observers_filt_20261448 -> observers_filt_20261216_114448（Dice ≥ 0.70，
每例至少保留 3 档，93 例）与 scalemapstrat_20261216_113622（合成 100 例）。

输出：runs/otsu_denominators_<stamp>/{layers.csv, summary.txt, manifest.json}
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / f"otsu_denominators_{time.strftime('%Y%m%d_%H%M%S')}"
EPS = (0.005, 0.01, 0.02, 0.04)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    syn = pd.read_csv(RUNS / "scalemapstrat_20261216_113622" / "patients.csv").set_index("patient")
    obs_all = pd.read_csv(RUNS / "observers_20261216_101756" / "observers.csv").set_index("patient")
    filt = pd.read_csv(RUNS / "observers_filt_20261216_114448" / "observers_filt.csv").set_index("patient")
    dcols = ["dice_0", "dice_0.5", "dice_1", "dice_1.5", "dice_2"]
    obs_all["n_valid_levels"] = (obs_all[dcols] >= 0.70).sum(axis=1)
    ids = sorted(syn.index)
    rows = []
    for pid in ids:
        s = syn.loc[pid]
        f = filt.loc[pid]
        r = dict(patient=pid)
        # 合成（100 例）：纳入、测量有效（有限且非 inf 的档位 ≥3；此处全为有限）、稳定达标
        r["syn_included"] = True
        r["syn_meas_valid"] = True
        for eps in EPS:
            v = float(s[f"cont_mix_{eps:g}"])
            r[f"syn_reached_{eps:g}"] = bool(np.isfinite(v))
            r[f"syn_band_{eps:g}"] = v if np.isfinite(v) else np.nan
        # Otsu 全样本：纳入（100）、测量有效（5 档中 Dice≥0.70 的档位数 ≥3 可估；全样本 5 档总可估）
        dv = obs_all.loc[pid, f"sd_1.5"]
        r["otsu_all_included"] = True
        r["otsu_all_valid_levels"] = int(obs_all.loc[pid, "n_valid_levels"])
        r["otsu_all_meas_valid"] = bool(obs_all.loc[pid, "n_valid_levels"] >= 3)
        for eps in EPS:
            v = float(obs_all.loc[pid, f"stab_{eps:g}"])
            r[f"otsu_all_reached_{eps:g}"] = bool(not np.isnan(v) and np.isfinite(v))
            r[f"otsu_all_band_{eps:g}"] = v if (np.isfinite(v)) else np.nan
        # Otsu 筛选（Dice≥0.70，≥3 档）：93 例
        r["otsu_filt_included"] = bool(not f["excluded"])
        if not f["excluded"]:
            for eps in EPS:
                v = float(f[f"stab_{eps:g}"])
                r[f"otsu_filt_reached_{eps:g}"] = bool(np.isfinite(v))
                r[f"otsu_filt_band_{eps:g}"] = v if np.isfinite(v) else np.nan
        else:
            for eps in EPS:
                r[f"otsu_filt_reached_{eps:g}"] = False
                r[f"otsu_filt_band_{eps:g}"] = np.nan
        rows.append(r)
    L = pd.DataFrame(rows)
    # 联合达标（合成且 Otsu 筛选在给定 eps 同时达标）
    for eps in EPS:
        L[f"joint_reached_{eps:g}"] = L[f"syn_reached_{eps:g}"] & L[f"otsu_filt_reached_{eps:g}"]
    L.to_csv(OUT / "layers.csv", index=False)

    lines = ["Otsu 分母四层（病例 ID 口径）", ""]
    lines.append(f"总病例 {len(L)}")
    lines.append(f"Otsu 全样本：纳入 {len(L)}，测量有效（5 档中 Dice≥0.70 ≥3 档） {int(L.otsu_all_meas_valid.sum())}")
    lines.append(f"Otsu 筛选：纳入（Dice≥0.70 每例≥3 档） {int(L.otsu_filt_included.sum())}，"
                 f"排除 {int((~L.otsu_filt_included).sum())}：{L.loc[~L.otsu_filt_included,'patient'].tolist()}")
    lines.append(f"两集合交集（合成 100 ∩ Otsu 筛选 93） {int(L.otsu_filt_included.sum())}")
    for eps in EPS:
        sf = f"syn_reached_{eps:g}"; of = f"otsu_filt_reached_{eps:g}"; jf = f"joint_reached_{eps:g}"
        lines.append(f"eps={eps:g}: 合成达标 {int(L[sf].sum())}/100；Otsu 筛选达标 {int(L[of].sum())}/93"
                     f"（分母 93）；Otsu 全样达标 {int(L[f'otsu_all_reached_{eps:g}'].sum())}/100；"
                     f"联合达标 {int(L[jf].sum())}/100（占 Otsu 筛选的 {int(L[jf].sum())/93*100:.1f}%）；"
                     f"仅合成达标 {int((L[sf]&~L[of]).sum())}，仅 Otsu 达标 {int((~L[sf]&L[of]).sum())}")
    # 在交集 93 例上
    sub = L[L.otsu_filt_included]
    for eps in (0.01,):
        a = sub[f"syn_band_{eps:g}"].dropna(); b = sub[f"otsu_filt_band_{eps:g}"].dropna()
        both = sub.dropna(subset=[f"syn_band_{eps:g}", f"otsu_filt_band_{eps:g}"])
        d = both[f"otsu_filt_band_{eps:g}"] - both[f"syn_band_{eps:g}"]
        lines.append(f"eps={eps:g} 交集上都达标 {len(both)}：合成中位 {both[f'syn_band_{eps:g}'].median():.3f}，"
                     f"Otsu 中位 {both[f'otsu_filt_band_{eps:g}'].median():.3f}，配对差中位 {d.median():.3f} "
                     f"[{d.quantile(.25):.3f}, {d.quantile(.75):.3f}]，正 {int((d>0).sum())} 负 {int((d<0).sum())} 零 {int((d==0).sum())}")
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "Otsu denominators four layers", "eps": list(EPS)}, indent=1), encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
