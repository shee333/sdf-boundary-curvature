"""Figure 1 — Decoupling of segmentation overlap and local curvature error.

(a) Dice, HD95 and ASSD vs perturbation wavelength (h = 1 mm).
(b) Curvature MAE vs wavelength on log-log axes, with the lambda^-2 reference.
(c) Matched-pair ratios (short vs long wavelength) under |dDice| <= 0.005.
(d) Curvature profiles for two perturbations with identical Dice.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = os.environ["FIGURE_OUT"]

mpl.rcParams.update({
    "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
    "font.size": 7.2,
    "axes.labelsize": 7.4,
    "axes.titlesize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "axes.unicode_minus": False,
})

# Okabe-Ito
C = {
    "circle": "#0072B2",
    "ellipse": "#009E73",
    "flower": "#CC79A7",
    "grey": "#7F7F7F",
    "orange": "#E69F00",
    "red": "#D55E00",
}

agg = pd.read_csv(HERE / "e1_agg.csv")
best = pd.read_csv(HERE / "e1_case_best.csv")
prof = pd.read_csv(HERE / "example_profiles.csv")

names = {"circle20": "圆（R = 20 mm）", "ellipse30x18": "椭圆（30 × 18 mm）",
         "flower4": "四瓣周期曲线"}
cols = {"circle20": C["circle"], "ellipse30x18": C["ellipse"], "flower4": C["flower"]}

fig = plt.figure(figsize=(7.2, 5.4))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.34,
                      left=0.075, right=0.975, top=0.945, bottom=0.085)

# ---------------------------------------------------------------- (a)
ax = fig.add_subplot(gs[0, 0])
sub = agg[(agg.h == 1.0) & (agg.A == 0.5)]
for s in names:
    d = sub[sub["shape"] == s].sort_values("lam")
    ax.plot(d.lam, d.dice, "-o", ms=3.0, lw=0.9, color=cols[s], label=names[s])
ax.set_xscale("log", base=2)
ax.set_xticks([4, 8, 16, 32])
ax.set_xticklabels(["4", "8", "16", "32"])
ax.set_xlabel("扰动波长 λ (mm)")
ax.set_ylabel("Dice（扰动掩膜对原掩膜）")
ax.set_ylim(0.975, 0.995)
ax.set_title("(a) Dice、ASSD 与扰动波长", pad=4)
ax.legend(loc="lower left", frameon=False, handlelength=1.4)

ax2 = ax.twinx()
d = sub[sub["shape"] == "circle20"].sort_values("lam")
ax2.plot(d.lam, d.assd, "--s", ms=2.6, lw=0.9, color=C["grey"])
ax2.set_ylabel("ASSD (mm)", color=C["grey"])
ax2.set_ylim(0.0, 0.62)
ax2.spines["right"].set_visible(True)
ax2.tick_params(axis="y", colors=C["grey"])
ax2.text(4.4, 0.53, "圆的 ASSD", fontsize=6.2, color=C["grey"])
ax2.text(4.4, 0.455, "曲率误差越小处 ASSD 越大", fontsize=6.0, color=C["grey"])

# ---------------------------------------------------------------- (b)
ax = fig.add_subplot(gs[0, 1])
sub = agg[(agg.A == 0.5) & (agg.h == 1.0)]
for s in names:
    d = sub[sub["shape"] == s].sort_values("lam")
    ax.plot(d.lam, d.mae, "-o", ms=3.0, lw=1.0, color=cols[s], label=names[s])
lam = np.array([3.4, 38.0])
ax.plot(lam, 0.36 * (lam / 3.4) ** -2.0, "--", lw=0.8, color="k", alpha=0.55)
ax.text(6.2, 0.16, r"斜率 $=-2$", fontsize=6.6, rotation=-31)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks([4, 8, 16, 32])
ax.set_xticklabels(["4", "8", "16", "32"])
ax.set_xlabel("扰动波长 λ (mm)")
ax.set_ylabel("曲率 MAE (mm$^{-1}$)")
ax.set_title("(b) 曲率 MAE 与扰动波长", pad=4)
ax.set_ylim(2e-3, 0.55)

# ---------------------------------------------------------------- (c)
ax = fig.add_subplot(gs[1, 0])
pairs = []
for key, g in best.groupby(["shape", "A", "h"]):
    g = g.sort_values("lam")
    g = g.groupby("lam").mae.mean().reset_index()
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            a, c = g.iloc[j], g.iloc[i]
            pairs.append((key[0], key[2], a.lam, c.lam, c.mae / a.mae))
P = pd.DataFrame(pairs, columns=["shape", "h", "lam_long", "lam_short", "ratio"])
sel = P[(P.lam_long == 32) & (P.lam_short == 4)]
labels = ["圆", "椭圆", "四瓣曲线"]
pos = np.arange(3)
data = [sel[sel["shape"] == k].ratio.values for k in ["circle20", "ellipse30x18", "flower4"]]
bp = ax.boxplot(data, positions=pos, widths=0.5, patch_artist=True, showfliers=False,
                medianprops=dict(color="k", lw=0.9),
                boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
for patch, k in zip(bp["boxes"], ["circle20", "ellipse30x18", "flower4"]):
    patch.set_facecolor(cols[k])
    patch.set_alpha(0.35)
for i, dd in enumerate(data):
    x = np.random.default_rng(i).normal(i, 0.075, len(dd))
    ax.plot(x, dd, "o", ms=1.5, color=cols[["circle20", "ellipse30x18", "flower4"][i]], alpha=0.6)
ax.set_xticks(pos)
ax.set_xticklabels(labels)
ax.set_yscale("log")
ax.set_ylabel("MAE 比值（λ = 4 mm / 32 mm）")
ax.set_title("(c) 分割质量匹配下的曲率 MAE 比", pad=4)
ax.axhline(1.0, color="k", lw=0.5, ls=":")
ax.text(2.45, 1.08, "相等", fontsize=6.2, ha="right")
ax.set_ylim(0.9, 400)

# ---------------------------------------------------------------- (d)
ax = fig.add_subplot(gs[1, 1])
mae_by_lam = {}
for lam, col, lw in [(32.0, C["circle"], 1.4), (8.0, C["red"], 1.4)]:
    d = prof[prof.lam == lam]
    e = d.kappa_est.values - d.kappa_true.values
    mae_by_lam[lam] = float(np.nanmean(np.abs(e)))
    ax.plot(d.s_mm, e, "-", lw=lw, color=col,
            label=f"λ = {lam:.0f} mm（MAE {mae_by_lam[lam]:.3f}）")
err_ratio = mae_by_lam[8.0] / mae_by_lam[32.0]
ax.axhspan(-0.01, 0.01, color=C["grey"], alpha=0.18, lw=0)
ax.text(2.5, -0.365, "灰带 = ±0.01 mm$^{-1}$ 容差", fontsize=6.2, color="#5A5A5A")
ax.axhline(0, color="k", lw=0.4, ls=":")
ax.set_xlabel("弧长 s (mm)")
ax.set_ylabel("估计 − 真值 (mm$^{-1}$)")
ax.set_title("(d) σ = 1.5 mm 时的曲率误差剖面", pad=4)
ax.legend(loc="upper right", frameon=False, handlelength=1.6)
ax.set_xlim(0, 125)
ax.set_ylim(-0.40, 0.40)

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
