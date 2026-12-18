"""Joint stability–retention framework and cross-method comparison.

(a) Feasible bandwidth set S(ε, ρ) = {σ: U(σ) ≤ ε, R(σ) ≥ ρ}: patient proportion
    P_feasible(ε, ρ) on the image-driven observer ensemble (93 ACDC patients).
(b) Best attainable retention R*(ε) = max_{σ: U(σ) ≤ ε} R(σ), continuous
    interpolation vs discrete grid, two error processes.
(c) Scale parameter required for matched stability U = ε across five curvature
    estimators (M1–M5).
(d) Absolute curvature amplitude retained at that matched stability: the
    structure that survives per unit of noise suppression.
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
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["FIGURE_OUT"])
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
     "red": "#D55E00", "purple": "#CC79A7", "grey": "#666666", "black": "#222222"}
METHOD_COLOR = {"M1": C["blue"], "M2": C["orange"], "M3": C["green"],
                "M4": C["red"], "M5": C["purple"]}
METHOD_MARK = {"M1": "o", "M2": "s", "M3": "^", "M4": "D", "M5": "v"}

P = pd.read_csv(HERE / "P_observer_amplitude.csv", index_col=0)
eps_lab = [f"{float(x):g}" for x in P.index]
rho_lab = [f"{float(x):g}" for x in P.columns]
M = P.values

fig = plt.figure(figsize=(7.15, 6.7))
gs = fig.add_gridspec(2, 2, hspace=0.50, wspace=0.34,
                      left=0.085, right=0.985, top=0.955, bottom=0.085)

# ---------- (a) heatmap P_feasible
axa = fig.add_subplot(gs[0, 0])
cmap = LinearSegmentedColormap.from_list("p", ["#f7fbff", "#9ecae1", "#2171b5", "#08306b"])
im = axa.imshow(M, vmin=0, vmax=1, aspect="auto", cmap=cmap, origin="lower")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        axa.text(j, i, f"{100*v:.0f}", ha="center", va="center", fontsize=6.0,
                 color="white" if v > 0.55 else "#222222")
axa.set_xticks(range(len(rho_lab)))
axa.set_xticklabels(rho_lab)
axa.set_yticks(range(len(eps_lab)))
axa.set_yticklabels(eps_lab)
axa.set_xlabel("minimum retention ρ")
axa.set_ylabel("curvature tolerance ε (mm⁻¹)")
axa.set_title("(a)  Feasible-bandwidth prevalence (observer set, n = 93)", loc="left", pad=5)
cb = fig.colorbar(im, ax=axa, fraction=0.045, pad=0.03)
cb.set_label("patients with S(ε, ρ) ≠ ∅ (%)", fontsize=6.2)
cb.ax.tick_params(labelsize=5.8, length=2)
for s in axa.spines.values():
    s.set_visible(False)
axa.tick_params(length=0)

# ---------- (b) R*(eps) continuous vs discrete, two error processes
axb = fig.add_subplot(gs[0, 1])
for src, lab, col, mk in [("observer", "observer set", C["orange"], "o"),
                          ("synthetic", "synthetic perturbation", C["blue"], "s")]:
    t = pd.read_csv(HERE / f"rstar_{src}_amplitude_summary.csv")
    axb.plot(t.eps, t.cont_median, color=col, lw=1.3, marker=mk, ms=3.2, label=lab)
    axb.fill_between(t.eps, t.cont_q25, t.cont_q75, color=col, alpha=0.16, lw=0)
t = pd.read_csv(HERE / "rstar_observer_amplitude_summary.csv")
axb.plot(t.eps, t.discrete_median, color=C["orange"], lw=0.7, ls=(0, (2, 1.6)),
         marker="o", ms=2.4, mfc="white", label="discrete grid (observer)")
axb.set_xscale("log")
axb.set_xticks([0.005, 0.01, 0.02, 0.04])
axb.set_xticklabels(["0.005", "0.01", "0.02", "0.04"])
axb.xaxis.set_minor_formatter(NullFormatter())
axb.set_xlabel("curvature tolerance ε (mm⁻¹)")
axb.set_ylabel("R*(ε): max amplitude retention")
axb.set_ylim(0, 0.62)
axb.set_title("(b)  Retention attainable under a stability cap", loc="left", pad=5)
axb.legend(loc="upper left", fontsize=6.0, handlelength=1.6)
axb.text(0.985, 0.03, "band = patient IQR", transform=axb.transAxes,
         ha="right", fontsize=5.9, color=C["grey"])

# ---------- (c) matched stability: parameter required
axc = fig.add_subplot(gs[1, 0])
ms = pd.read_csv(HERE / "matched_stability.csv")
for meth in ["M1", "M2", "M3", "M4", "M5"]:
    d = ms[ms.method == meth].sort_values("U")
    if len(d) == 0:
        continue
    axc.plot(d.U, d.param_mm, color=METHOD_COLOR[meth], lw=1.1,
             marker=METHOD_MARK[meth], ms=3.0, label=meth)
axc.set_xscale("log")
axc.invert_xaxis()
axc.set_xticks([0.04, 0.02, 0.01, 0.005])
axc.set_xticklabels(["0.04", "0.02", "0.01", "0.005"])
axc.xaxis.set_minor_formatter(NullFormatter())
axc.set_xlabel("stability cap U = ε (mm⁻¹)")
axc.set_ylabel("scale parameter required (mm)")
axc.set_title("(c)  Scale needed for matched stability", loc="left", pad=5)
axc.legend(loc="upper left", fontsize=6.0, ncol=5, handlelength=1.1, columnspacing=0.6)
axc.set_ylim(0, 23)
axc.text(0.985, 0.04, "12 ACDC patients, K = 8 replicas; M1 and M3 overlap",
         transform=axc.transAxes, ha="right", fontsize=5.9, color=C["grey"])

# ---------- (d) absolute amplitude retained at matched stability
axd = fig.add_subplot(gs[1, 1])
for meth in ["M1", "M2", "M3", "M4", "M5"]:
    d = ms[ms.method == meth].sort_values("U")
    if len(d) == 0:
        continue
    axd.plot(d.U, d.amp_abs, color=METHOD_COLOR[meth], lw=1.1,
             marker=METHOD_MARK[meth], ms=3.2, label=meth)
axd.set_xscale("log")
axd.invert_xaxis()
axd.set_xticks([0.04, 0.02, 0.01, 0.005])
axd.set_xticklabels(["0.04", "0.02", "0.01", "0.005"])
axd.xaxis.set_minor_formatter(NullFormatter())
axd.set_xlabel("stability cap U = ε (mm⁻¹)")
axd.set_ylabel("retained curvature amplitude (mm⁻¹)")
axd.set_title("(d)  Structure that survives matched stability", loc="left", pad=5)
axd.legend(loc="lower left", fontsize=6.0, ncol=5, handlelength=1.1, columnspacing=0.6)
axd.set_ylim(0, 0.19)
# annotate relative spread at U = 0.01
sub = ms[np.isclose(ms.U, 0.01)]
lo, hi = sub.amp_abs.min(), sub.amp_abs.max()
axd.annotate(f"U = 0.01: {100*lo/hi:.0f}–100% of max\nacross estimators",
             xy=(0.01, sub.amp_abs.median()), xytext=(0.017, 0.155),
             fontsize=5.9, color=C["grey"],
             arrowprops=dict(arrowstyle="-", lw=0.5, color=C["grey"]))

fig.savefig(OUT, dpi=400, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
