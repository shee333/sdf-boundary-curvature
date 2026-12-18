"""Cross-estimator analytic comparison: six curvature estimators under matched
perturbation geometry (96 configurations, 3 shapes x 2 amplitudes x 4 wavelengths
x 2 pixel spacings x 2 phases). (a) median MAE at each estimator's own best
scale versus perturbation wavelength; (b) error-parameter curves at lambda = 8
and 32 mm; (c) valid-anchor fraction and single-mask runtime."""
from __future__ import annotations
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["FIGURE_OUT"])
plt.rcParams.update({
    "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.unicode_minus": False,
})
C = {"M0": "#444444", "M1": "#0072B2", "M2": "#E69F00", "M3": "#009E73",
     "M4": "#D55E00", "M5": "#CC79A7"}
MK = {"M0": "x", "M1": "o", "M2": "s", "M3": "^", "M4": "D", "M5": "v"}
d = pd.read_csv(HERE / "cases.csv")
d = d[d.valid_frac >= 0.5]
best = d.sort_values("mae").groupby(["case_id", "method"], as_index=False).first()

fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), gridspec_kw={"wspace": 0.46})
ax = axes[0]
for m in ["M0", "M1", "M2", "M3", "M4", "M5"]:
    b = best[best.method == m]
    g = b.groupby("lambda_target").mae.median()
    ax.plot(g.index, g.values, color=C[m], lw=1.1, marker=MK[m], ms=3.0, label=m)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks([4, 8, 16, 32]); ax.set_xticklabels(["4", "8", "16", "32"])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("扰动波长 λ (mm)")
ax.set_ylabel("中位 MAE (mm$^{-1}$)")
ax.set_title("(a) 最优尺度下的误差", loc="left", pad=4)
ax.legend(loc="lower left", ncol=2, fontsize=5.8, handlelength=1.0, columnspacing=0.7)
ax.set_ylim(2e-3, 2)

ax = axes[1]
for m in ["M1", "M2", "M3", "M4", "M5"]:
    for lam, ls in [(8.0, "--"), (32.0, "-")]:
        g = d[(d.method == m) & (d.lambda_target == lam)].groupby("param").mae.median()
        ax.plot(g.index, g.values, color=C[m], lw=1.0, ls=ls, marker=MK[m], ms=2.2)
ax.set_yscale("log")
ax.set_xlabel("尺度参数 (mm)")
ax.set_ylabel("中位 MAE（对 Γη，mm$^{-1}$）")
ax.set_title("(b) 误差—尺度，λ = 8 / 32 mm", loc="left", pad=4)
ax.set_xticks([0, 4, 8, 12, 16])
ax.set_xlim(-0.5, 16.5)
ax.text(0.98, 0.04, "颜色：M1–M5", transform=ax.transAxes, ha="right",
        fontsize=5.8, color="#666666")

ax = axes[2]
rows = []
for m in ["M0", "M1", "M2", "M3", "M4", "M5"]:
    b = best[best.method == m]
    rows.append((m, b.valid_frac.median(), b.time_s.median() * 1000))
off = {"M0": (5, -2), "M1": (-14, -9), "M2": (-15, 4), "M3": (4, -8), "M4": (-13, 6), "M5": (5, 2)}
for m, v, t in rows:
    ax.scatter([v], [t], color=C[m], marker=MK[m], s=26, zorder=3)
    ax.annotate(m, (v, t), textcoords="offset points", xytext=off[m], fontsize=6.0, color=C[m])
ax.set_yscale("log")
ax.set_xlabel("有效锚点比例")
ax.set_ylabel("单掩膜耗时 (ms)")
ax.set_title("(c) 覆盖率与耗时", loc="left", pad=4)
ax.set_xlim(0.3, 1.04)
ax.text(0.02, 0.97, "实线 λ=32；虚线 λ=8", transform=ax.transAxes, ha="left", va="top", fontsize=5.6, color="#666666")
fig.savefig(OUT, dpi=400, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
