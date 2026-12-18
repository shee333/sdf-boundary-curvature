
"""实验 B：解析真值验证。

(a) M1、M3、M4 在解析配置上的 MAE 与稳定性 U 的关系（每个点一个参数档）；
(b) 幅度比（估计/真值）与真值 MAE 的对照；
(c) 峰 F1（允许距离 5 mm 与 2.5 mm 两种）与真值 MAE 的对照；
(d) 选定达标参数（U≤0.01，取最细参数）时的峰精确率、召回率与峰数（圆形负对照单列）。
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
C = {"M1": "#0072B2", "M3": "#009E73", "M4": "#D55E00"}
MK = {"M1": "o", "M3": "^", "M4": "D"}
d = pd.read_csv(HERE / "analytic_recovery.csv")
d25 = pd.read_csv(HERE / "analytic_recovery_d2.5.csv")
d = d.merge(d25[["shape", "h", "xi", "method", "param", "peak_f1"]], on=["shape", "h", "xi", "method", "param"], suffixes=("", "_d25"))
d["shape_zh"] = d["shape"].map({"circle20": "圆", "ellipse30x18": "椭圆", "flower4": "四瓣曲线", "bump": "局部凸起"})

# 每个配置每个方法选最小达标参数
sel = d[d.U <= 0.01].sort_values("param").groupby(["shape", "h", "xi", "method"]).head(1)

fig = plt.figure(figsize=(7.3, 5.2))
gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.34, left=0.085, right=0.975, top=0.945, bottom=0.10)

ax = fig.add_subplot(gs[0, 0])
for m in ("M1", "M3", "M4"):
    s = d[(d.method == m) & (d["shape"] != "circle20")]
    ax.scatter(s.U, s.mae, s=6, alpha=0.35, color=C[m], linewidths=0, label=m)
    ss = sel[(sel.method == m) & (sel["shape"] != "circle20")]
    ax.scatter(ss.U, ss.mae, s=22, facecolor="none", edgecolor=C[m], linewidths=0.8, marker=MK[m])
ax.axvline(0.01, color="k", lw=0.6, ls=":")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("稳定性 U (mm$^{-1}$)"); ax.set_ylabel("MAE 对真值 (mm$^{-1}$)")
ax.set_title("(a) 误差—稳定性（椭圆与四瓣曲线）", loc="left", pad=4)
ax.legend(loc="lower left", ncol=3, fontsize=5.8, handlelength=0.8)
ax.text(0.011, 2e-4, "U ≤ 0.01", fontsize=5.6, color="#555555")

ax = fig.add_subplot(gs[0, 1])
for m in ("M1", "M3", "M4"):
    s = d[(d.method == m) & (d["shape"] != "circle20") & (d.amp_ratio < 20)]
    ax.scatter(s.mae, s.amp_ratio, s=6, alpha=0.35, color=C[m], linewidths=0, label=m)
    ss = sel[(sel.method == m) & (sel["shape"] != "circle20")]
    ax.scatter(ss.mae, ss.amp_ratio, s=22, facecolor="none", edgecolor=C[m], linewidths=0.8, marker=MK[m])
ax.axhline(1, color="k", lw=0.5, ls=":")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("MAE 对真值 (mm$^{-1}$)"); ax.set_ylabel("幅度比（估计 / 真值）")
ax.set_title("(b) 幅度比与真值误差", loc="left", pad=4)
ax.set_ylim(0.2, 6)
ax.text(0.98, 0.05, "空心点：最小达标参数（U≤0.01）", transform=ax.transAxes, ha="right", fontsize=5.6, color="#555555")

ax = fig.add_subplot(gs[1, 0])
for m in ("M1", "M3"):
    s = d[(d.method == m) & (d["shape"] != "circle20")]
    ax.scatter(s.mae, s.peak_f1, s=6, alpha=0.30, color=C[m], linewidths=0, label=f"{m}·5 mm")
    s2 = d[(d.method == m) & (d["shape"] != "circle20")]
    ax.scatter(s2.mae, s2.peak_f1_d25, s=6, alpha=0.30, color=C[m], marker="x", linewidths=0.5, label=f"{m}·2.5 mm")
    ss = sel[(sel.method == m) & (sel["shape"] != "circle20")]
    ax.scatter(ss.mae, ss.peak_f1, s=25, facecolor="none", edgecolor=C[m], linewidths=0.8)
ax.set_xscale("log")
ax.set_xlabel("MAE 对真值 (mm$^{-1}$)"); ax.set_ylabel("峰 F1")
ax.set_ylim(0, 1.02)
ax.set_title("(c) 峰 F1 与真值误差", loc="left", pad=4)
ax.legend(loc="lower right", ncol=2, fontsize=5.4, handlelength=0.8, columnspacing=0.6)

ax = fig.add_subplot(gs[1, 1])
labels, prec, rec, n, col, shape = [], [], [], [], [], []
for m in ("M1", "M3"):
    for sh in ("ellipse30x18", "flower4", "bump"):
        s = sel[(sel.method == m) & (sel["shape"] == sh)]
        if len(s) == 0: continue
        labels.append(f"{m}\n" + {"ellipse30x18": "椭圆", "flower4": "四瓣", "bump": "凸起"}[sh])
        prec.append(s.peak_precision.median()); rec.append(s.peak_recall.median())
        n.append(s.n_peaks.median()); col.append(C[m])
    s = d[(d.method == m) & (d["shape"] == "circle20") & (d.U <= 0.02)]
    kk = s.sort_values("param").groupby(["h", "xi"]).head(1)
    labels.append(f"{m}\n圆\n(U≤0.02)")
    prec.append(0); rec.append(0)
    n.append(kk.n_peaks.median() if len(kk) else np.nan); col.append(C[m])
x = np.arange(len(labels))
ax.bar(x - 0.2, np.array(prec, dtype=float), width=0.38, color=col, alpha=0.85, label="精确率")
ax.bar(x + 0.2, np.array(rec, dtype=float), width=0.38, color=col, alpha=0.4, label="召回率")
for i, v in enumerate(n):
    if np.isfinite(v):
        ax.text(x[i], 1.05, f"峰数 {v:.0f}", ha="center", fontsize=5.4, color="#333333")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=5.0)
ax.set_ylim(0, 1.22); ax.set_ylabel("峰指标（中位）")
ax.set_title("(d) 达标参数下的峰回收（圆无真峰）", loc="left", pad=4)
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=5.4, handlelength=0.8)

fig.savefig(OUT, dpi=400, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
