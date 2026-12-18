"""Figure 1 — 真实数据：ACDC 舒张末期短轴中段图像、左室掩膜与曲率剖面。

(a)(b) 两例不同像素间距的患者，灰阶图像上叠加左室内膜轮廓；
       红色段为按右室腔距离划分的室间隔。
(c)    同一病例在五个带宽下的曲率剖面。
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
    "figure.dpi": 300, "savefig.dpi": 600,
})
C = {"blue": "#0072B2", "orange": "#E69F00", "red": "#D55E00",
     "grey": "#7F7F7F", "green": "#009E73", "purple": "#CC79A7"}

prof = pd.read_csv(HERE / "acdc_profiles.csv")

fig = plt.figure(figsize=(7.2, 5.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], wspace=0.18, hspace=0.28,
                      left=0.05, right=0.98, top=0.95, bottom=0.09)

for k, (name, lab) in enumerate([("patient001", "(a)"), ("patient050", "(b)")]):
    ax = fig.add_subplot(gs[0, k])
    z = np.load(HERE / f"{name}.npz")
    img = z["img"]
    v1, v2 = np.percentile(img[img > 0], [1, 99])
    ny, nx = img.shape
    ax.imshow(img, cmap="gray", vmin=v1, vmax=v2, origin="lower",
              extent=[0, nx * z["hx"], 0, ny * z["hy"]])
    pts, d = z["pts"], z["d"]
    ax.plot(pts[:, 0], pts[:, 1], "-", color="#00E5FF", lw=1.0)
    sept = d <= 15.0
    ax.plot(pts[sept, 0], pts[sept, 1], "-", color=C["orange"], lw=1.8)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    ax.set_xlim(cx - 48, cx + 48)
    ax.set_ylim(cy - 48, cy + 48)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{lab}  {name}, 间距 {z['hx']:.2f} mm", pad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)

ax = fig.add_subplot(gs[1, :])
d1 = prof[prof.patient == "patient001"]
cmap = plt.get_cmap("viridis")
for i, sg in enumerate([1.5, 2.0, 3.0, 4.0, 6.0]):
    ax.plot(d1.s_mm, d1[f"k{sg:g}"], lw=0.9, color=cmap(i / 4.6),
            label=f"σ = {sg:g} mm")
ax.axhline(0, color="k", lw=0.4, ls=":")
ax.set_xlabel("沿轮廓的弧长 (mm)")
ax.set_ylabel("有符号曲率 (mm$^{-1}$)")
ax.set_title("(c)  patient001 的曲率剖面", pad=3, loc="left", x=0.01)
ax.legend(loc="upper right", frameon=False, ncol=2, handlelength=1.4,
          columnspacing=0.9, borderaxespad=0.2)
ax.set_xlim(0, d1.s_mm.max())
ax.set_ylim(-0.45, 0.45)

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
