"""Figure 5 — image-driven observer ensemble versus synthetic perturbation."""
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
    "font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "font.size": 7.2,
    "axes.labelsize": 7.4, "axes.titlesize": 7.4, "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8, "legend.fontsize": 6.2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 600, "axes.unicode_minus": False,
})
C = {"blue": "#0072B2", "orange": "#E69F00", "red": "#D55E00",
     "grey": "#7F7F7F", "green": "#009E73", "purple": "#CC79A7"}

cont = pd.read_csv(HERE / "contours.csv")
z = np.load(HERE / "crop.npz")
sd = pd.read_csv(HERE / "sd_curves_v10.csv")
stab = pd.read_csv(HERE / "stab_detail_v10.csv")

fig = plt.figure(figsize=(7.2, 5.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.85], wspace=0.30, hspace=0.40,
                      left=0.075, right=0.98, top=0.94, bottom=0.09)

# (a) contours
ax = fig.add_subplot(gs[0, 0])
img = z["img"]; hx = float(z["hx"]); hy = float(z["hy"])
v1, v2 = np.percentile(img, [1, 99])
ax.imshow(img, cmap="gray", vmin=v1, vmax=v2, origin="lower",
          extent=[z["x0"] * hx, (z["x1"]) * hx, z["y0"] * hy, (z["y1"]) * hy])
cols = [C["orange"], C["green"], C["purple"], C["red"], C["blue"]]
for i, (src, g) in enumerate(cont[cont.source != "expert"].groupby("source")):
    ax.plot(g.x, g.y, "-", lw=0.7, color=cols[i], alpha=0.9,
            label="图像驱动轮廓" if i == 0 else None)
g = cont[cont.source == "expert"]
ax.plot(g.x, g.y, "-", lw=1.0, color="w", label="专家")
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title("(a) 专家轮廓与五组图像驱动轮廓", pad=3)
ax.legend(loc="lower right", frameon=False, handlelength=1.2, fontsize=6.0)
ax.set_xlabel("x (mm)", labelpad=2)
ax.set_ylabel("y (mm)")

# (b) SD curves
ax = fig.add_subplot(gs[0, 1])
ax.plot(sd.sigma, sd.synthetic, "-o", ms=3.0, lw=1.1, color=C["blue"],
        label="合成扰动")
ax.plot(sd.sigma, sd.observers, "-s", ms=2.8, lw=1.1, color=C["red"],
        label="图像驱动观察者")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([1.5, 2, 3, 4, 6, 8]); ax.set_xticklabels(["1.5", "2", "3", "4", "6", "8"])
ax.minorticks_off()
ax.set_xlabel("带宽 σ (mm)")
ax.set_ylabel("跨实现曲率标准差")
ax.set_title("(b) 标准差随带宽的变化", pad=3)
ax.legend(loc="lower left", frameon=False, handlelength=1.4)

# (c) stable bandwidth
ax = fig.add_subplot(gs[1, :])
eps = [0.005, 0.01, 0.02, 0.04]
pos = np.arange(len(eps))
for off, src, col, lab in [(-0.18, "synthetic", C["blue"], "合成扰动"),
                           (0.18, "observers", C["red"], "图像驱动")]:
    data = [stab[(stab.source == src) & (stab.method == "continuous") &
                 (stab.eps == e)].sigma.replace(np.inf, np.nan).dropna().values for e in eps]
    bp = ax.boxplot(data, positions=pos + off, widths=0.28, patch_artist=True,
                    showfliers=False, medianprops=dict(color="k", lw=0.8),
                    boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5),
                    capprops=dict(lw=0.5))
    for patch in bp["boxes"]:
        patch.set_facecolor(col); patch.set_alpha(0.45)
    ax.plot([], [], "s", color=col, ms=4, label=lab)
ax.set_xticks(pos)
ax.set_xticklabels(["0.005\n100/77", "0.01\n100/92", "0.02\n100/93", "0.04\n100/93"])
ax.set_xlabel("容差 ε (mm$^{-1}$)；括号内为作图例数（合成 / 图像驱动）")
ax.set_ylabel("稳定带宽 (mm)")
ax.set_title("(c) 不同容差下的稳定带宽", pad=3)
ax.legend(loc="upper right", frameon=False, handlelength=1.0)

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
