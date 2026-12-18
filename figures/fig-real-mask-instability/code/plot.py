"""Figure 2 — Curvature of real LV masks is unstable under a 0.5 mm boundary perturbation.

ACDC ED mid-slice, 100 patients. One frozen correlated normal perturbation
(RMS 0.5 mm, correlation length 3 mm); median Dice to the original mask 0.990.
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
})
C = {"blue": "#0072B2", "orange": "#E69F00", "red": "#D55E00", "grey": "#7F7F7F",
     "green": "#009E73"}

sig = pd.read_csv(HERE / "e3_sigma.csv")
cases = pd.read_csv(HERE / "e3_cases.csv")
exam = pd.read_csv(HERE / "e3_example.csv")

fig = plt.figure(figsize=(7.2, 4.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1.0, 1.0],
                      hspace=0.46, wspace=0.30,
                      left=0.085, right=0.985, top=0.945, bottom=0.085)

# ---------------------------------------------------------------- (a)
ax = fig.add_subplot(gs[0, 0])
s = sig[(sig.sigma > 0) & sig.dk.notna()]
ax.plot(s.sigma, s.dk, "-o", ms=3.0, lw=1.1, color=C["red"], label=r"中位 $|\Delta\kappa|$")
ax.plot(s.sigma, s.kmabs, "-s", ms=2.8, lw=1.0, color=C["blue"], label=r"中位 $|\kappa|$")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([0.75, 1, 1.5, 2, 3, 4, 6, 8])
ax.set_xticklabels(["0.75", "1", "1.5", "2", "3", "4", "6", "8"])
ax.minorticks_off()
ax.set_xlabel("估计带宽 σ (mm)")
ax.set_ylabel("mm$^{-1}$")
_r = s.loc[(s.sigma - 1.5).abs().idxmin()]
ax.set_title("(a) 曲率量级与扰动引起的曲率变化", pad=4)
ax.legend(loc="lower left", frameon=False, handlelength=1.5)
ax.set_ylim(1.0e-3, 0.30)


# ---------------------------------------------------------------- (b)
ax = fig.add_subplot(gs[1, 0])
levels = [1.5, 3.0, 6.0]
data = [cases[cases.sigma == l].dk_median_abs.dropna().values for l in levels]
parts = ax.violinplot(data, positions=np.arange(3), widths=0.72, showextrema=False)
for pc, col in zip(parts["bodies"], [C["red"], C["orange"], C["green"]]):
    pc.set_facecolor(col)
    pc.set_alpha(0.35)
    pc.set_edgecolor(col)
    pc.set_linewidth(0.6)
for i, d in enumerate(data):
    ax.plot([i, i], [np.percentile(d, 10), np.percentile(d, 90)], "-", color=col, lw=0.7, alpha=0.7)
    ax.plot([i], [np.median(d)], "_", ms=9, color="k", mew=1.0)
ax.set_xticks(np.arange(3))
ax.set_xticklabels([f"σ = {l:g} mm" for l in levels])
ax.set_ylabel(r"逐例中位 $|\Delta\kappa|$")
ax.set_title("(b) 100 例患者的逐例中位 |Δκ|", pad=4)
ax.set_yscale("log")
ax.set_ylim(3e-4, 1.0)
ax.axhline(0.01, color=C["grey"], lw=0.6, ls="--")
ax.text(2.45, 0.0115, "0.01 mm$^{-1}$", fontsize=6.0, color=C["grey"], ha="right")

# ---------------------------------------------------------------- (c), (d)
for row, (sg, col, tag) in enumerate([(1.5, C["red"], "c"), (4.0, C["blue"], "d")]):
    ax = fig.add_subplot(gs[row, 1])
    d = exam[exam.sigma == sg]
    ax.plot(d.s_norm, d.M, "-", color="k", lw=0.6, alpha=0.65, label="原掩膜")
    ax.plot(d.s_norm, d.Mp, "-", color=col, lw=0.75, alpha=0.95, label="0.5 mm 扰动后")
    ax.set_ylabel("κ (mm$^{-1}$)")
    ax.set_title(f"({tag}) σ = {sg:g} mm 时的曲率剖面", pad=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.42, 0.42)
    ax.axhline(0, color="k", lw=0.35, ls=":")
    if row == 1:
        ax.set_xlabel("归一化弧长 s / L")
    ax.legend(loc="upper right", frameon=False, handlelength=1.5, ncol=2,
              columnspacing=0.9, borderaxespad=0.1)

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
