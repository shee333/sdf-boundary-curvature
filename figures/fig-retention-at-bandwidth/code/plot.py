"""Structural retention at each patient's own stable bandwidth (recomputed).

Curvature is re-estimated at the patient's continuous stable bandwidth rather
than interpolated between the seven candidate bands, so peak counts are
integers measured at that bandwidth. Fractions are relative to sigma = 1.5 mm.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["FIGURE_OUT"])
plt.rcParams.update({
    "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
})
C = {"blue": "#0072B2", "orange": "#E69F00", "grey": "#666666"}

d = pd.read_csv(HERE / "points_v10.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharex=True,
                         gridspec_kw={"wspace": 0.28})

for ax, col, lab, color in [
        (axes[0], "amp_ret_self", "(a) 曲率幅度保留率", C["blue"]),
        (axes[1], "peak_ret_self", "(b) 局部峰数保留率", C["orange"])]:
    ax.scatter(d.sigma_self, d[col], s=6.5, color=color, alpha=0.65,
               linewidths=0, rasterized=True)
    med_y = d[col].median()
    med_x = d.sigma_self.median()
    ax.axhline(med_y, color=C["grey"], lw=0.6, ls=(0, (4, 2)))
    ax.axvline(med_x, color=C["grey"], lw=0.6, ls=(0, (4, 2)))
    ax.annotate(f"中位 {100*med_y:.1f}%", xy=(3.45, med_y), xytext=(0, 3),
                textcoords="offset points", fontsize=6.3, color=C["grey"])
    ax.set_xlabel("患者自身稳定带宽 (mm)")
    ax.set_title(lab, loc="left", pad=4)
    ax.set_ylim(0.05, 0.45)
    ax.set_xlim(3.3, 5.85)
axes[0].set_ylabel("相对 σ = 1.5 mm 的保留率")
axes[0].text(0.03, 0.94, f"n = {len(d)} 例", transform=axes[0].transAxes,
             fontsize=6.3, va="top")
fig.savefig(OUT, dpi=400, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
