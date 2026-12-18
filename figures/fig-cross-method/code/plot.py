
"""跨方法验证：M1（高斯 SDF）与 M3（局部二次拟合），100 例 ACDC，同一批 24 份副本。

(a) 两方法的稳定性 U 与尺度参数（中位与四分位）；
(b) 等稳定性（同一 ε 下各自最小达标参数）的绝对幅度与相对幅度（相对本方法 1.5 mm）；
(c) 同 ε 下两方法的峰数（同一患者配对）；
(d) 独立副本 8+8+8 复验：选尺组达标后，组 2 与组 3 在同一带宽的达标例数（20 例，探索性）。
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
    "font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "font.size": 7,
    "axes.labelsize": 7.2, "axes.titlesize": 7.4, "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4, "legend.fontsize": 6.0, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.unicode_minus": False,
})
C = {"M1": "#0072B2", "M3": "#009E73"}
MK = {"M1": "o", "M3": "^"}
d = pd.read_csv(HERE / "curves100.csv")
sel = pd.read_csv(HERE / "selected100.csv")
ho = pd.read_csv(HERE / "holdout.csv")

fig = plt.figure(figsize=(7.3, 5.2))
gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.32, left=0.085, right=0.975, top=0.945, bottom=0.10)

ax = fig.add_subplot(gs[0, 0])
for m in ("M1", "M3"):
    g = d[d.method == m].groupby("param").U.median()
    ax.plot(g.index, g.values, "-" + MK[m], color=C[m], ms=3.4, lw=1.1, label=f"{m} 中位 U")
    q1 = d[d.method == m].groupby("param").U.quantile(.25)
    q3 = d[d.method == m].groupby("param").U.quantile(.75)
    ax.fill_between(g.index, q1.values, q3.values, color=C[m], alpha=0.12, lw=0)
ax.axhline(0.01, color="k", lw=0.6, ls=":")
ax.set_yscale("log")
ax.set_xlabel("尺度参数 (mm)"); ax.set_ylabel("患者内稳定性 U (mm$^{-1}$)")
ax.set_title("(a) 稳定性—尺度曲线（100 例中位与四分位）", loc="left", pad=4)
ax.legend(loc="upper right", fontsize=5.8, handlelength=1.2)
ax.set_xticks([1, 2, 4, 6, 8, 10])

ax = fig.add_subplot(gs[0, 1])
eps = [0.005, 0.01, 0.02, 0.04]
for m in ("M1", "M3"):
    s = sel[sel.method == m]
    amp = [s[(s.eps == e) & (s.reached == True)].amp_abs.median() for e in eps]
    rel = [s[(s.eps == e) & (s.reached == True)].amp_ret.median() for e in eps]
    ax.plot(eps, amp, "-" + MK[m], color=C[m], ms=3.6, lw=1.1, label=f"{m} 绝对幅度")
    ax.plot(eps, rel, "--" + MK[m], color=C[m], ms=3.0, lw=0.9, mfc="white", label=f"{m} 相对幅度")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(eps); ax.set_xticklabels(["0.005", "0.01", "0.02", "0.04"]); ax.minorticks_off()
ax.set_xlabel("稳定性上限 ε (mm$^{-1}$)"); ax.set_ylabel("保留幅度（mm$^{-1}$ 或比值）")
ax.set_title("(b) 同一 ε 下的绝对与相对幅度（实线/虚线）", loc="left", pad=4)
ax.legend(loc="lower right", fontsize=5.2, handlelength=1.2)

ax = fig.add_subplot(gs[1, 0])
w = 0.36
for k, m in enumerate(("M1", "M3")):
    s = sel[sel.method == m]
    ad = s.groupby("eps").peaks.median()
    rl = s.groupby("eps").peak_ret.median()
    x = np.arange(len(eps)) + (k - 0.5) * w
    ax.bar(x - 0.09, [ad.get(e, np.nan) for e in eps], width=0.17, color=C[m], alpha=0.9, label=f"{m} 峰数")
    ax.bar(x + 0.09, [100 * rl.get(e, np.nan) for e in eps], width=0.17, color=C[m], alpha=0.35, label=f"{m} 峰数保留(%)")
ax.set_xticks(np.arange(len(eps))); ax.set_xticklabels(["0.005", "0.01", "0.02", "0.04"])
ax.set_ylim(0, 62)
ax.set_xlabel("稳定性上限 ε (mm$^{-1}$)"); ax.set_ylabel("峰数 / 保留率 (%)")
ax.set_title("(c) 同一 ε 下的峰数（100 例中位）", loc="left", pad=4)
ax.legend(loc="upper left", fontsize=5.2, handlelength=0.9, ncol=2, columnspacing=0.6)

ax = fig.add_subplot(gs[1, 1])
hex_ = [0.01, 0.02, 0.04]
for k, m in enumerate(("M1", "M3")):
    g_ = ho[ho.method == m]
    n = []
    for e in hex_:
        s = g_[g_.eps == e]
        rs = s[s.reached_select]
        n.append((int(rs.verify2.sum()), int(rs.verify3.sum())))
    x = np.arange(len(hex_)) + (k - 0.5) * w
    ax.bar(x - 0.09, [v[0] for v in n], width=0.17, color=C[m], alpha=0.9, label=f"{m} 组 2 达标")
    ax.bar(x + 0.09, [v[1] for v in n], width=0.17, color=C[m], alpha=0.35, label=f"{m} 组 3 达标")
    for xx, v in zip(x, n):
        ax.text(xx - 0.09, v[0] + 0.3, str(v[0]), ha="center", fontsize=5.2, color="#333333")
        ax.text(xx + 0.09, v[1] + 0.3, str(v[1]), ha="center", fontsize=5.2, color="#333333")
ax.set_xticks(np.arange(len(hex_))); ax.set_xticklabels(["0.01", "0.02", "0.04"])
ax.set_ylim(0, 22); ax.set_yticks([0, 5, 10, 15, 20])
ax.set_xlabel("稳定性上限 ε (mm$^{-1}$)"); ax.set_ylabel("仍达标患者数（n = 20）")
ax.set_title("(d) 独立副本复验（20 例，探索性）", loc="left", pad=4)
ax.legend(loc="upper right", fontsize=5.2, handlelength=0.9, ncol=2, columnspacing=0.6)

fig.savefig(OUT, dpi=400, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
