"""Figure 3 — The measurement floor of local curvature on real LV masks.

(a) Tolerance epsilon vs the bandwidth required to reach it (100 patients).
(b) Standard deviation of kappa vs bandwidth, all patients, with local slopes.
(c) Septal vs lateral wall: the floor is not anatomy-dependent.
(d) Ratio of SD between two error correlation lengths vs the spectral prediction.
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
    "font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "font.size": 7.2, "axes.labelsize": 7.4,
    "axes.titlesize": 7.6, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 600, "axes.unicode_minus": False,
})
C = {"blue": "#0072B2", "orange": "#E69F00", "red": "#D55E00",
     "grey": "#7F7F7F", "green": "#009E73", "purple": "#CC79A7"}

bt = pd.read_csv(HERE / "bandwidth_v10.csv")
eps = bt[bt.dataset == "synthetic"].sort_values("eps").rename(columns={
    "median": "continuous_med", "q25": "continuous_q25", "q75": "continuous_q75",
    "discrete_median": "discrete_med"})
sdp = pd.read_csv(HERE / "sd_patients_v10.csv", index_col=0)
sep = pd.read_csv(HERE / "septal_lateral.csv", index_col=0)
rat = pd.read_csv(HERE / "spectrum_ratio.csv")

fig = plt.figure(figsize=(7.2, 5.0))
gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.32,
                      left=0.08, right=0.975, top=0.94, bottom=0.10)

# ---------------------------------------------------------------- (a)
ax = fig.add_subplot(gs[0, 0])
ax.fill_between(eps.eps, eps.continuous_q25, eps.continuous_q75,
                color=C["blue"], alpha=0.22, lw=0)
ax.plot(eps.eps, eps.continuous_med, "-o", color=C["blue"], ms=3.2, lw=1.1,
        label="连续估计")
ax.plot(eps.eps, eps.discrete_med, "s", ms=3.6, mfc="white",
        mec=C["orange"], mew=0.9, label="离散候选网格")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([0.005, 0.01, 0.02, 0.04])
ax.set_xticklabels(["0.005", "0.01", "0.02", "0.04"])
ax.minorticks_off()
ax.set_yticks([2, 3, 4, 6, 8])
ax.set_yticklabels(["2", "3", "4", "6", "8"])
ax.set_xlabel("容差 ε (mm$^{-1}$)")
ax.set_ylabel("所需带宽 σ (mm)")
ax.set_title("(a) 不同容差所需的带宽", pad=4)
ax.legend(loc="lower left", frameon=False, fontsize=6.5, handlelength=1.3)
ax.set_xlim(0.0038, 0.055)
ax.set_ylim(1.5, 9.5)


# ---------------------------------------------------------------- (b)
ax = fig.add_subplot(gs[0, 1])
sig = np.array([float(c) for c in sdp.columns])
for _, row in sdp.iterrows():
    ax.plot(sig, row.values, "-", color=C["grey"], lw=0.35, alpha=0.30)
med_sd = sdp.median(axis=0).values
ax.plot(sig, med_sd, "-o", color=C["red"], ms=3.0, lw=1.3, label="100 例中位")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([1, 2, 4, 8])
ax.set_xticklabels(["1", "2", "4", "8"])
ax.minorticks_off()
ax.set_xlabel("估计带宽 σ (mm)")
ax.set_ylabel("跨副本曲率标准差")
ax.set_title("(b) 标准差随带宽的变化", pad=4)
ax.legend(loc="lower left", frameon=False, handlelength=1.5)
for i in range(len(sig) - 1):
    s = np.log(med_sd[i + 1] / med_sd[i]) / np.log(sig[i + 1] / sig[i])
    ax.annotate(f"{s:.1f}", ((sig[i] * sig[i + 1]) ** 0.5, np.sqrt(med_sd[i] * med_sd[i + 1])),
                textcoords="offset points", xytext=(0, 7), ha="center",
                fontsize=5.8, color=C["red"])
ax.set_ylim(5e-4, 0.3)

# ---------------------------------------------------------------- (c)
ax = fig.add_subplot(gs[1, 0])
x = sep.lateral.values
y = sep.septal.values
ax.plot([0.006, 0.09], [0.006, 0.09], "-", color="k", lw=0.6)
ax.plot(x, y, "o", ms=2.6, color=C["green"], alpha=0.75, mew=0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("游离壁标准差 (mm$^{-1}$)")
ax.set_ylabel("室间隔标准差 (mm$^{-1}$)")
ax.set_title("(c) σ = 2 mm 时室间隔与游离壁的标准差", pad=4)
r = np.median(y / x)
ax.text(0.0085, 0.062, f"中位比值 {r:.2f}\nn = {len(x)} 例",
        fontsize=6.4, color=C["green"])
ax.set_xticks([0.01, 0.02, 0.04])
ax.set_xticklabels(["0.01", "0.02", "0.04"])
ax.set_yticks([0.01, 0.02, 0.04])
ax.set_yticklabels(["0.01", "0.02", "0.04"])
ax.minorticks_off()
ax.set_xlim(0.006, 0.09)
ax.set_ylim(0.006, 0.09)

# ---------------------------------------------------------------- (d)
ax = fig.add_subplot(gs[1, 1])
xx = np.logspace(np.log10(0.9), np.log10(8.2), 60)
model = np.sqrt(6.0 / 1.5) * ((xx**2 + 1.5**2 / 2) / (xx**2 + 6.0**2 / 2)) ** 1.25
ax.plot(xx, model, "--", color="k", lw=0.8, label="谱模型")
for src, h, col, mk, lab in [("LV masks", 1.5625, C["red"], "o", "左室掩膜，h = 1.56 mm"),
                             ("analytic circle", 1.5625, C["orange"], "^", "解析圆，h = 1.56 mm"),
                             ("analytic circle", 0.5, C["blue"], "s", "解析圆，h = 0.5 mm")]:
    d = rat[(rat.source == src) & np.isclose(rat.h, h)]
    ax.plot(d.sigma, d.ratio, mk + "-", color=col, ms=3.2, lw=1.0, label=lab)
ax.axhline(1.0, color=C["grey"], lw=0.5, ls=":")
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 8])
ax.set_xticklabels(["1", "2", "4", "8"])
ax.minorticks_off()
ax.set_xlabel("估计带宽 σ (mm)")
ax.set_ylabel("标准差比（ξ = 6 mm / 1.5 mm）")
ax.set_title("(d) 两个相关长度的标准差比", pad=4)
ax.legend(loc="upper left", frameon=False, handlelength=1.6)
ax.set_ylim(0.2, 3.4)

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
