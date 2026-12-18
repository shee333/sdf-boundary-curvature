
"""实验 A：网格可行域。

(a) 合成扰动线：离散网格可行比例（上行数值）与连续插值可行比例（下行数值）；
(b) 图像驱动观察者线，同色标与 (a)；
(c) 两线差值（连续−离散，百分点）；
(d) 每例分类（两遍均可 / 仅加密后 / 仅插值 / 均不可行）在各格点的例数；
(e) 最大保留率 R*(ε) 随容差，直接验证值覆盖 0.505。
"""
from __future__ import annotations
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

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
C = {"blue": "#0072B2", "orange": "#E69F00", "red": "#D55E00", "grey": "#7F7F7F",
     "green": "#009E73", "purple": "#CC79A7"}
gs = pd.read_csv(HERE / "grid_summary.csv")
rs = pd.read_csv(HERE / "rstar_summary.csv")
eps = [0.005, 0.01, 0.02, 0.04]
rhos = [0.1, 0.2, 0.3, 0.5, 0.7]
cmap = LinearSegmentedColormap.from_list("p", ["#f7fbff", "#9ecae1", "#2171b5", "#08306b"])

def mat(ds, col):
    s = gs[gs.dataset == ds]
    out = np.zeros((len(eps), len(rhos)))
    for i, e in enumerate(eps):
        for j, r in enumerate(rhos):
            v = s[np.isclose(s.eps, e) & np.isclose(s.rho, r)]
            out[i, j] = v[col].iloc[0] if len(v) else np.nan
    return out

fig = plt.figure(figsize=(7.3, 6.4))
gsp = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.52, left=0.07, right=0.975, top=0.955, bottom=0.115)

def heat(ax, M, title, nmat, ds_label):
    im = ax.imshow(M, vmin=0, vmax=100, aspect="auto", cmap=cmap, origin="lower")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i + 0.16, f"{M[i,j]:.0f}", ha="center", va="center", fontsize=6.2,
                    color="white" if M[i, j] > 55 else "#222222")
            ax.text(j, i - 0.20, f"({int(nmat[i,j])})", ha="center", va="center", fontsize=5.2,
                    color="white" if M[i, j] > 55 else "#666666")
    ax.set_xticks(range(len(rhos))); ax.set_xticklabels([f"{r:g}" for r in rhos])
    ax.set_yticks(range(len(eps))); ax.set_yticklabels([f"{e:g}" for e in eps])
    ax.set_xlabel("最低保留率 ρ"); ax.set_ylabel("容差 ε (mm$^{-1}$)")
    ax.set_title(title, loc="left", pad=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    return im

A = mat("synthetic", "pct_verified"); An = mat("synthetic", "n_feas_verified")
B = mat("observer", "pct_verified"); Bn = mat("observer", "n_feas_verified")
Ad = mat("synthetic", "pct_d")
ax = fig.add_subplot(gsp[0, 0]); im = heat(ax, A, "(a) 合成扰动：已验证可行 (%)", An, "syn")
cb = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.02); cb.set_label("患者比例 (%)", fontsize=5.6)
cb.ax.tick_params(labelsize=5.2, length=2)
ax = fig.add_subplot(gsp[0, 1]); heat(ax, B, "(b) 图像驱动：已验证可行 (%)", Bn, "obs")
ax = fig.add_subplot(gsp[0, 2]); D = A - B
im = ax.imshow(D, vmin=-60, vmax=60, aspect="auto", cmap="RdBu_r", origin="lower")
for i in range(D.shape[0]):
    for j in range(D.shape[1]):
        ax.text(j, i, f"{D[i,j]:+.0f}", ha="center", va="center", fontsize=6.0)
ax.set_xticks(range(len(rhos))); ax.set_xticklabels([f"{r:g}" for r in rhos])
ax.set_yticks(range(len(eps))); ax.set_yticklabels([f"{e:g}" for e in eps])
ax.set_title("(c) 差值：合成 − 图像驱动（百分点）", loc="left", pad=5)
ax.set_xlabel("最低保留率 ρ"); ax.set_ylabel("容差 ε (mm$^{-1}$)")
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.02); cb.set_label("百分点差", fontsize=5.6)
cb.ax.tick_params(labelsize=5.2, length=2)

# (d) classification at eps=0.04, rho=0.5 and eps=0.01,rho=0.2
ax = fig.add_subplot(gsp[1, 0])
gc = pd.read_csv(HERE / "grid_case.csv")
cells = [("synthetic", 0.04, 0.5), ("observer", 0.04, 0.5), ("synthetic", 0.01, 0.2), ("observer", 0.01, 0.2)]
cats = ["both", "only_c", "interp_only", "only_d", "neither", "not_computable"]
cols = {"both": C["blue"], "only_c": C["green"], "interp_only": C["orange"],
        "only_d": C["purple"], "neither": C["grey"], "not_computable": "#BBBBBB"}
labels = {"both": "两遍均可行", "only_c": "仅加密后（已直接验证）", "interp_only": "仅插值（未证实）",
          "only_d": "仅原网格", "neither": "均不可行", "not_computable": "不可计算"}
x = np.arange(len(cells))
bottom = np.zeros(len(cells))
for cat in cats:
    hts = []
    for ds, e, r in cells:
        g = gc[(gc.dataset == ds) & np.isclose(gc.eps, e) & np.isclose(gc.rho, r)]
        hts.append((g.cls == cat).sum())
    hts = np.array(hts)
    ax.bar(x, hts, bottom=bottom, color=cols[cat], width=0.62, label=labels[cat])
    bottom += hts
ax.set_xticks(x); ax.set_xticklabels(["合成\n0.04/0.5", "图像\n0.04/0.5", "合成\n0.01/0.2", "图像\n0.01/0.2"], fontsize=5.8)
ax.set_ylabel("患者例数"); ax.set_title("(d) 两遍判定分类", loc="left", pad=4)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=5.0,
          handlelength=0.7, columnspacing=0.6, borderaxespad=0)

# (e) R*(eps)
ax = fig.add_subplot(gsp[1, 1])
for ds, col, mk, lab in [("synthetic", C["blue"], "o", "合成扰动"), ("observer", C["orange"], "s", "图像驱动")]:
    t = rs[rs.dataset == ds].sort_values("eps")
    ax.plot(t.eps, t.rstar_verified, "-" + mk, color=col, ms=3.4, lw=1.1, label=f"{lab}·直接验证")
    ax.fill_between(t.eps, t.rstar_verified_lo, t.rstar_verified_hi, color=col, alpha=0.15, lw=0)
    ax.plot(t.eps, t.rstar_d, ":", marker=mk, color=col, ms=2.8, lw=0.8, mfc="white", label=f"{lab}·离散网格")
ax.set_xscale("log"); ax.set_xticks(eps); ax.set_xticklabels(["0.005", "0.01", "0.02", "0.04"])
ax.minorticks_off()
t0 = rs[(rs.dataset == "synthetic") & np.isclose(rs.eps, 0.04)].iloc[0]
ax.plot([0.04], [t0.rstar_verified], "o", color=C["blue"], ms=5, mfc="none", mew=1.0)
ax.annotate(f"合成 ε=0.04：{t0.rstar_verified:.2f}\n[{t0.rstar_verified_lo:.2f}, {t0.rstar_verified_hi:.2f}]",
            xy=(0.04, t0.rstar_verified), xytext=(0.0105, 0.035), fontsize=5.8, color=C["blue"],
            arrowprops=dict(arrowstyle="-", lw=0.5, color=C["blue"]))
ax.set_ylim(0, 0.62)
ax.set_xlabel("容差 ε (mm$^{-1}$)"); ax.set_ylabel("R*(ε)：最大幅度保留率")
ax.set_title("(e) 稳定上限下的最大保留率", loc="left", pad=4)
ax.legend(loc="upper left", fontsize=5.4, handlelength=1.2)

# (f) 差值（已验证 − 离散）比例
ax = fig.add_subplot(gsp[1, 2])
for ds, col, mk, lab in [("synthetic", C["blue"], "o", "合成扰动"), ("observer", C["orange"], "s", "图像驱动")]:
    s = gs[(gs.dataset == ds) & np.isclose(gs.rho, 0.2)].sort_values("eps")
    ax.plot(s.eps, s.diff_pp, "-" + mk, color=col, ms=3.2, lw=1.0, label=lab)
    ax.fill_between(s.eps, s.ci_lo_pp, s.ci_hi_pp, color=col, alpha=0.15, lw=0)
ax.axhline(0, color="k", lw=0.5, ls=":")
ax.set_xscale("log"); ax.set_xticks(eps); ax.set_xticklabels(["0.005", "0.01", "0.02", "0.04"])
ax.minorticks_off()
ax.set_xlabel("容差 ε (mm$^{-1}$)"); ax.set_ylabel("已验证 − 离散（百分点）")
ax.set_title("(f) ρ = 0.2 时的比例差", loc="left", pad=4)
ax.legend(loc="upper left", fontsize=5.6, handlelength=1.2)

fig.savefig(OUT, dpi=400, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
