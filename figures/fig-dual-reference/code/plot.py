
"""图：双参考误差——同一批观测相对扰动曲线 Γη 与原曲线 Γ0 的曲率误差。

(a) 固定 1.5 mm 带宽下两种参考的 MAE 随波长（中位与四分位）；
(b) 122 对分割质量匹配观测的误差比，按选尺方式三行（固定 1.5、按 Γη 选、按 Γ0 选）与两种参考；
(c) 共同支撑有效率按波长与像素间距；
(d) 固定 1.5 mm 下共享支撑锚点与只要求 1.5 mm 有效的锚点的比值。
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
    "axes.labelsize": 7.2, "axes.titlesize": 7.5, "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4, "legend.fontsize": 6.0, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.unicode_minus": False,
})
C = {"eta": "#0072B2", "orig": "#D55E00", "grey": "#7F7F7F", "green": "#009E73"}

g = pd.read_csv(HERE / "fixed15_common.csv")
pairs = pd.read_csv(HERE / "pairs.csv")
summ = pd.read_csv(HERE / "summary.csv")
eff = pd.read_csv(HERE / "effective_rates.csv")

fig = plt.figure(figsize=(7.2, 5.3))
gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.34, left=0.085, right=0.975, top=0.945, bottom=0.09)

ax = fig.add_subplot(gs[0, 0])
for col, lab, c in [("e_eta", "对 Γη（注入细节）", C["eta"]), ("e_orig", "对 Γ0（原解剖）", C["orig"])]:
    m = g.groupby("wave")[col].median()
    q1 = g.groupby("wave")[col].quantile(.25); q3 = g.groupby("wave")[col].quantile(.75)
    ax.plot(m.index, m.values, "-o", color=c, ms=3.2, lw=1.1, label=lab)
    ax.fill_between(m.index, q1.values, q3.values, color=c, alpha=0.15, lw=0)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks([4, 8, 16, 32]); ax.set_xticklabels(["4", "8", "16", "32"])
ax.minorticks_off()
ax.set_xlabel("扰动波长 λ (mm)")
ax.set_ylabel("曲率平均绝对误差 (mm$^{-1}$)")
ax.set_title("(a) 固定 1.5 mm 带宽下的误差", loc="left", pad=4)
ax.legend(loc="upper right", handlelength=1.6)

ax = fig.add_subplot(gs[0, 1])
rows = ["fixed 1.5 mm", "selected by Γη", "selected by Γ0"]
names = {"fixed 1.5 mm": "固定 1.5 mm", "selected by Γη": "按 Γη 选尺", "selected by Γ0": "按 Γ0 选尺"}
y = np.arange(len(rows))
for i, r in enumerate(rows):
    se = summ[(summ.row == r) & (summ.target == "Γη")].iloc[0]
    so = summ[(summ.row == r) & (summ.target == "Γ0")].iloc[0]
    for j, (s, c, off) in enumerate([(se, C["eta"], -0.16), (so, C["orig"], 0.16)]):
        ax.plot([s.block_ci_lo, s.block_ci_hi], [i + off, i + off], color=c, lw=1.0)
        ax.plot([s.ratio_median], [i + off], "o" if j == 0 else "s", color=c, ms=4)
        ax.text(s.block_ci_hi * 1.06, i + off, f"{s.ratio_median:.2f}", va="center", fontsize=5.8, color=c)
ax.set_xscale("log"); ax.set_xlim(0.55, 14)
ax.set_yticks(y); ax.set_yticklabels([names[r] for r in rows])
ax.axvline(1, color=C["grey"], lw=0.6, ls=":")
ax.set_xlabel("短波对长波的误差比（中位与 95% 区间）")
ax.set_title("(b) 配对比值：两种参考与两种选尺", loc="left", pad=4)
ax.text(0.98, 0.06, "圆：Γη   方：Γ0　1362 对 / 282 配置", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8, color="#555555")
ax.set_ylim(-0.55, 2.55)

ax = fig.add_subplot(gs[1, 0])
w = eff[eff.stratum == "wave"]
x = np.arange(len(w))
ax.bar(x - 0.18, 100 * w.frac_common.values, width=0.34, color=C["eta"], label="共同支撑（全部带宽）")
ax.bar(x + 0.18, 100 * w.frac_v15.values, width=0.34, color=C["green"], alpha=0.65, label="1.5 mm 处有效")
ax.set_xticks(x); ax.set_xticklabels([f"{float(v):g}" for v in w.value])
ax.set_ylim(0, 108); ax.set_ylabel("锚点有效比例 (%)"); ax.set_xlabel("扰动波长 λ (mm)")
ax.set_title("(c) 共同支撑的有效锚点比例", loc="left", pad=4)
ax.legend(loc="lower right", fontsize=5.6, handlelength=1.0)
ax.text(0.02, 0.94, f"整体：{100*eff[eff.stratum=='all'].frac_common.iloc[0]:.1f}% / {100*eff[eff.stratum=='all'].frac_v15.iloc[0]:.1f}%",
        transform=ax.transAxes, fontsize=5.8, va="top", color="#555555")

ax = fig.add_subplot(gs[1, 1])
q = eff[eff.stratum == "|kappa_eta| quantile"]
h = eff[eff.stratum == "h"]
xx = np.arange(len(q))
ax.plot(xx, 100 * q.frac_common.values, "-o", color=C["blue"] if "blue" in C else C["eta"], ms=3.2, lw=1.1)
ax.set_xticks(xx); ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
ax.set_ylim(40, 70); ax.set_ylabel("共同支撑比例 (%)"); ax.set_xlabel("|κ| 观测内四分位")
ax.set_title("(d) 有效率随曲率量级的变化", loc="left", pad=4)
ax.text(0.02, 0.06, "按像素间距：" + "，".join(f"{float(r.value):g} mm {100*r.frac_common:.0f}%" for r in h.itertuples()),
        transform=ax.transAxes, fontsize=5.4, color="#555555")

fig.savefig(OUT, dpi=400, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
