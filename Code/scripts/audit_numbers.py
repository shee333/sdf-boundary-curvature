#!/usr/bin/env python3
"""审计脚本：把论文正文中的每个数字从原始运行记录重算一遍。

用途不是重新做实验，而是回答一个具体问题——稿子里写的数与 runs/ 下的表
是否能逐项对上。凡对不上的，一律以本脚本输出为准修正正文。

运行：python3 Code/scripts/audit_numbers.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "Code" / "runs"
RNG = np.random.default_rng(20261216)
NBOOT = 50000


def boot_median(x, n=NBOOT):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    meds = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def show(name, val, lo=None, hi=None, fmt="{:.4g}"):
    if lo is None:
        print(f"{name:<46s} {fmt.format(val)}")
    else:
        print(f"{name:<46s} {fmt.format(val)}  [{fmt.format(lo)}, {fmt.format(hi)}]")


print("=" * 78)
print("A. ACDC 盘点")
inv = pd.read_csv(RUNS / "acdc_inventory.csv")
sp = inv.spacing_mm.apply(lambda s: float(str(s).strip("[]").split(",")[0]))
print(f"病例数 {len(inv)}, ok {int(inv.ok.sum())}")
show("面内间距 min / median / max (mm)",
     np.median(sp), fmt="{:.3f}")
print(f"{'':<46s} min {sp.min():.3f}  max {sp.max():.3f}")
print(f"{'LV 非空层数 min-max':<46s} {inv.n_slices_lv.min()}-{inv.n_slices_lv.max()}")
print(f"{'LV 面积 min-max (mm2)':<46s} {inv.lv_area_mm2.min():.0f}-{inv.lv_area_mm2.max():.0f}")
print(f"{'多连通 / 孔洞 / 触边':<46s} "
      f"{(inv.n_components > 1).sum()} / {int(inv.holes.sum())} / {int(inv.touches_border.sum())}")

print("=" * 78)
print("B. E1 解析频率实验")
e1 = pd.read_csv(RUNS / "E1_20261216_054557" / "cases.csv")
best = (e1.sort_values("mae")
          .groupby("case_id", as_index=False).first())

# B1 Dice / HD95 / ASSD，圆，h=1，A=0.5
c = e1[(e1["shape"] == "circle20") & (e1.A == 0.5) & (e1.h == 1.0)]
print("\nB1 圆 A=0.5 h=1：各波长 Dice / HD95 / ASSD（跨相位均值）")
for lam in [4.0, 8.0, 16.0, 32.0]:
    g = c[c.lambda_target == lam]
    print(f"  lambda={lam:>4.0f}  Dice={g.dice.mean():.4f}  "
          f"HD95={g.hd95.mean():.2f} ({g.hd95.min():.2f}-{g.hd95.max():.2f})  "
          f"ASSD={g.assd.mean():.3f}")

# B2 表 2
print("\nB2 最优带宽下的 MAE (mm^-1)，h=1，A=0.5")
for shape in ["circle20", "ellipse30x18", "flower4"]:
    row = []
    for lam in [4.0, 8.0, 16.0, 32.0]:
        g = best[(best["shape"] == shape) & (best.A == 0.5) &
                 (best.h == 1.0) & (best.lambda_target == lam)]
        row.append(g.mae.mean())
    print(f"  {shape:<12s} " + "  ".join(f"{v:.4f}" for v in row))
print(f"  全表 MAE 范围: lambda=32 时 {best[best.lambda_target==32].mae.min():.4f}"
      f"-{best[best.lambda_target==32].mae.max():.4f}; "
      f"lambda=4 时 {best[best.lambda_target==4].mae.min():.4f}"
      f"-{best[best.lambda_target==4].mae.max():.4f}")

# B3 对数斜率：两种口径
print("\nB3 对数斜率")
# 口径一：36 个（形状 x 振幅 x 间距），每种波长的 8 次相位实现取中位
g36 = best.groupby(["shape", "A", "h", "lambda_target"], as_index=False).mae.median()
slopes, corrs = [], []
for (sh, A, h), g in g36.groupby(["shape", "A", "h"]):
    x, y = np.log(g.lambda_target.values), np.log(g.mae.values)
    s, _ = np.polyfit(x, y, 1)
    slopes.append(s); corrs.append(np.corrcoef(x, y)[0, 1])
slopes = np.array(slopes); corrs = np.array(corrs)
m, lo, hi = boot_median(slopes)
print("  口径一：36 组聚合（每波长取相位中位）")
show("    斜率中位数（自助 95% CI）", m, lo, hi, "{:.3f}")
print(f"{'':<50s} IQR {np.percentile(slopes,25):.3f} 至 {np.percentile(slopes,75):.3f}")
print(f"{'':<50s} 范围 {slopes.min():.3f} 至 {slopes.max():.3f}")
print(f"{'':<50s} 相关系数中位 {np.median(corrs):.3f}")

# 口径二：288 次单独实现各自拟合
slopes2, corrs2 = [], []
for (sh, A, h, px, py, psi), g in best.groupby(["shape", "A", "h", "phase_x", "phase_y", "psi"]):
    x, y = np.log(g.lambda_target.values), np.log(g.mae.values)
    s, _ = np.polyfit(x, y, 1)
    slopes2.append(s); corrs2.append(np.corrcoef(x, y)[0, 1])
slopes2 = np.array(slopes2)
m2, lo2, hi2 = boot_median(slopes2)
print("  口径二：288 次单独实现")
show("    斜率中位数（自助 95% CI）", m2, lo2, hi2, "{:.3f}")
print(f"{'':<50s} 范围 {slopes2.min():.3f} 至 {slopes2.max():.3f}")

print("  按振幅（36 组口径，限制 2*pi*A/lam <= 1）：")
for A in [0.25, 0.5, 1.0]:
    ss = []
    for (sh, AA, h), g in g36.groupby(["shape", "A", "h"]):
        if AA != A:
            continue
        g = g[(2 * np.pi * A / g.lambda_target.values) <= 1.0]
        if len(g) < 3:
            continue
        s, _ = np.polyfit(np.log(g.lambda_target.values), np.log(g.mae.values), 1)
        ss.append(s)
    print(f"    A={A}: 中位 {np.median(ss):.3f}  (n={len(ss)})")

# B4 最优带宽随波长
print("\nB4 逐例最优带宽中位数 (mm)")
for lam in [4.0, 8.0, 16.0, 32.0]:
    g = best[best.lambda_target == lam]
    print(f"  lambda={lam:>4.0f}  median sigma*={g.sigma.median():.2f}")

# B5 匹配 Dice 配对
print("\nB5 匹配 Dice 的配对（每例先取最优带宽，再在同一相位内配对）")
rows = []
for (sh, A, h, px, py, psi), g in best.groupby(
        ["shape", "A", "h", "phase_x", "phase_y", "psi"]):
    for l1, l2 in [(8, 4), (16, 8), (16, 4), (32, 16), (32, 8), (32, 4)]:
        a = g[g.lambda_target == l1]
        b = g[g.lambda_target == l2]
        if len(a) == 0 or len(b) == 0:
            continue
        ra, rb = a.iloc[0], b.iloc[0]
        if abs(ra.dice - rb.dice) <= 0.005 and abs(ra.hd95 - rb.hd95) <= 0.25:
            rows.append(((sh, A, h, px, py, psi), l1, l2, rb.mae / ra.mae))
pair = pd.DataFrame(rows, columns=["cfg", "lam_s", "lam_l", "ratio"])
print(f"  配对总数 {len(pair)}")
for l1, l2 in [(8, 4), (16, 8), (16, 4), (32, 16), (32, 8), (32, 4)]:
    g = pair[(pair.lam_s == l1) & (pair.lam_l == l2)]
    print(f"  {l1:>2d}->{l2:<2d}  n={len(g):>4d}  中位比 {g.ratio.median():.1f}")
def block_boot(df, n=NBOOT):
    gs = [g.ratio.values for _, g in df.groupby("cfg")]
    meds = []
    for _ in range(n):
        idx = RNG.integers(0, len(gs), len(gs))
        meds.append(np.median(np.concatenate([gs[i] for i in idx])))
    return float(np.median(np.concatenate(gs))), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))

m, lo, hi = block_boot(pair)
show("总体中位比（按配置整块自助 95% CI）", m, lo, hi, "{:.2f}")
q = pair[(pair.lam_s == 32) & (pair.lam_l == 4)].ratio
m, lo, hi = boot_median(q)
show("  32->4 中位比（自助 95% CI）", m, lo, hi, "{:.1f}")
print(f"{'':<46s} IQR {pair.ratio.quantile(.25):.1f}-{pair.ratio.quantile(.75):.1f}, "
      f"超过 3x 的比例 {100*(pair.ratio>3).mean():.1f}%")

print("=" * 78)
print("C. E3 真实掩膜扰动")
e3 = pd.read_csv(RUNS / "E3pilot_20261216_094653" / "cases.csv")
e3 = e3[e3.ok == True]
print(f"有效行 {len(e3)}, 病例 {e3.patient.nunique()}")
show("中位 Dice", e3.dice.median(), fmt="{:.4f}")
show("中位 HD95 (mm)", e3.hd95.median(), fmt="{:.2f}")
# 每例按带宽取一行
g15 = e3[np.isclose(e3.sigma, 1.5)]
show("sigma=1.5 中位 |dk|", g15.dk_median_abs.median())
m, lo, hi = boot_median(g15.dk_median_abs)
show("  -> 自助 95% CI", m, lo, hi)
show("sigma=1.5 中位 |k|", g15.kappa_median_abs.median())
ratio_pt = (g15.dk_median_abs / g15.kappa_median_abs).values
m, lo, hi = boot_median(ratio_pt)
show("逐例比值中位（自助 95% CI）", m, lo, hi, "{:.3f}")
pooled = g15.dk_median_abs.median() / g15.kappa_median_abs.median()
print(f"{'合并中位数之比':<46s} {pooled:.3f}")
print("\n表 4 复算：")
for sg in [1.5, 2.0, 3.0, 4.0, 6.0, 8.0]:
    g = e3[np.isclose(e3.sigma, sg)].dropna(subset=["dk_median_abs"])
    if len(g) < 10:
        continue
    dk, p90, k = g.dk_median_abs.median(), g.dk_p90_abs.median(), g.kappa_median_abs.median()
    print(f"  sigma={sg:>4.2f}  n={len(g):>3d}  |dk|={dk:.4f}  p90={p90:.4f}  |k|={k:.4f}  比值={dk/k:.2f}")

print("=" * 78)
print("D. 尺度图（最低可报告尺度）")
pat = pd.read_csv(RUNS / "scalemap_20261216_093714" / "patients.csv")
print(f"病例 {len(pat)}")
for eps in ["0.005", "0.01", "0.02", "0.04"]:
    col = f"sigma_min_eps{eps}"
    v = pat[col].replace(np.inf, np.nan).dropna()
    print(f"  eps={eps:<6s} n={len(v):>3d} 中位 {v.median():.2f}  "
          f"IQR {v.quantile(.25):.1f}-{v.quantile(.75):.1f}")
show("sigma_min_median 中位数", pat.sigma_min_median.median(), fmt="{:.2f}")
show("sigma_min_median 标准差", pat.sigma_min_median.std(), fmt="{:.2f}")

# 逐锚点比例
anc = pd.read_parquet(RUNS / "scalemap_20261216_093714" / "anchors.parquet")
v = anc.sigma_min.replace(np.inf, np.nan).dropna()
for thr in [4.0, 6.0]:
    print(f"  sigma_min={thr:g} 的锚点占比 {100*(anc.sigma_min <= thr).mean():.0f}%")
print(f"  sigma_min>8 的锚点占比 {100*(anc.sigma_min == np.inf).mean():.1f}%")

# 室间隔/游离壁 SD 比值
print("\nD2 室间隔 vs 游离壁（逐例中位 SD 之比，再取跨病例中位）")
ratios = {}
for sg in [1, 2, 3, 4]:
    col = f"sd_{sg:g}"
    rs = []
    for pid, g in anc.groupby("patient"):
        s = g.loc[g.septal, col].median()
        l = g.loc[~g.septal, col].median()
        if np.isfinite(s) and np.isfinite(l) and l > 0:
            rs.append(s / l)
    ratios[sg] = np.array(rs)
    m, lo, hi = boot_median(rs)
    print(f"  sigma={sg}: n={len(rs)} 中位 {m:.3f} [{lo:.3f}, {hi:.3f}]")
# 每位患者先在四个带宽上取中位，再跨患者自助
per_patient = np.median(np.vstack([np.array(v) for v in ratios.values()]), axis=0)
m, lo, hi = boot_median(per_patient)
show("合并（逐例中位后自助 95% CI）", m, lo, hi, "{:.3f}")

print("=" * 78)
print("E. 谱迁移")
sd = pd.read_parquet(RUNS / "spectrum_20261216_094552" / "sd.parquet")
print(f"行 {len(sd)}, 病例 {sd.patient.nunique()}, xi {sorted(sd.xi.unique())}")
piv = sd.groupby(["sigma", "xi"]).sd.median().unstack()
piv["ratio"] = piv[6.0] / piv[1.5]
print("  xi=6 / xi=1.5 的标准差之比（先取各带宽的中位 SD，再作比）：")
for sg, row in piv.iterrows():
    print(f"    sigma={sg:>3.1f}  中位比 {row['ratio']:.2f}")

print("=" * 78)
print("F. E2 选尺对照")
e2 = pd.read_csv(RUNS / "E2pilot_20261216_095654" / "cases.csv")
print(e2.groupby("method").mae.agg(["mean", "median", "count"]).to_string())

print("=" * 78)
print("G. E0 椭圆核验")
e0 = json.load(open(RUNS / "E0_ellipse_bias.json"))
print(json.dumps(e0, indent=2, ensure_ascii=False)[:1200])

print("=" * 78)
print("H. E2 非平稳正对照")
ns = pd.read_csv(RUNS / "E2ns_20261216_103757" / "cases.csv")
m6 = ns[ns.method == "M6"]
m7 = ns[ns.method == "M7"]
orc = ns[ns.method == "oracle"].set_index("case").mae
b6 = m6.groupby("case").mae.min()
b7 = m7.groupby("case").mae.min()
print(f"最佳固定带宽（逐例）平均 MAE: {b6.mean():.4f}")
print(f"最佳自适应（逐例）平均 MAE:   {b7.mean():.4f}")
print(f"oracle 平均 MAE:              {orc.mean():.4f}")
gain_orc = (b6 - orc) / b6 * 100
print(f"oracle 相对最佳固定改善:      {gain_orc.min():.1f}% 至 {gain_orc.max():.1f}%, "
      f"中位 {gain_orc.median():.1f}%")
gain7 = (b6 - b7) / b6 * 100
print("逐例最佳自适应相对最佳固定的改善（%）：")
print("  " + "  ".join(f"{c.split('_')[0]}:{v:.1f}" for c, v in gain7.items()))
fixed = m7[(m7.c_v == 1.0) & (m7.gamma == 0.05)].set_index("case").mae
print(f"固定参数 c_V=1, gamma=0.05 平均 MAE: {fixed.mean():.4f} "
      f"（比最佳固定高 {(fixed.mean()-b6.mean())/b6.mean()*100:.1f}%）")

dg = RUNS / "E2ns_diag_20261216"
vc = pd.read_csv(dg / "variance_contrast.csv").set_index("sigma")
print(f"V(1mm) 粗糙/平滑: {vc.loc[1.0,'v_rough']:.4f} / {vc.loc[1.0,'v_smooth']:.4f}，"
      f"SD 比 {np.sqrt(vc.loc[1.0,'v_rough']/vc.loc[1.0,'v_smooth']):.2f}")
bc = pd.read_csv(dg / "bias_compare.csv").set_index("sigma")
print("偏差估计 vs 实际误差（中位 |.|）：")
for sg in (0.75, 1.0):
    print(f"  sigma={sg}: est {bc.loc[sg,'est_bias']:.4f}, actual {bc.loc[sg,'actual_bias']:.4f}, "
          f"倍数 {bc.loc[sg,'actual_bias']/bc.loc[sg,'est_bias']:.0f}")
an = pd.read_csv(dg / "anchors.csv")
print(f"oracle sigma 中位: 粗糙 {an[an.rough].oracle_sigma.median():.1f}, "
      f"平滑 {an[~an.rough].oracle_sigma.median():.1f}")
print(f"选择 sigma 中位:   粗糙 {an[an.rough].selected_sigma.median():.1f}, "
      f"平滑 {an[~an.rough].selected_sigma.median():.1f}")
print(f"选择与 oracle 一致率: {100*np.mean(an.selected_sigma==an.oracle_sigma):.1f}%")

print("=" * 78)
print("I. 4.6 mm 处的结构保留率（由 4/6 mm 档单调插值）")
ret = pd.read_csv(RUNS / "retention_20261216_095300" / "summary.csv").set_index("sigma")
from scipy.interpolate import PchipInterpolator
for col, name in [("retention_median", "幅度"), ("peak_retention", "峰")]:
    y = ret[col].values.astype(float)
    x = np.log(ret.index.values.astype(float))
    f = PchipInterpolator(x, np.log(y), extrapolate=False)
    for sg in (4.6, 5.0, 5.2):
        print(f"  {name} @ {sg} mm: {100*np.exp(f(np.log(sg))):.1f}%")

print("=" * 78)
print("J. E1 双真值（相对扰动曲线 Γη 与相对原曲线 Γ0）")
two = pd.read_csv(RUNS / "E1two_20261216_113218" / "cases.csv")
disc = pd.read_csv(RUNS / "E1_20261216_054557" / "cases.csv")[["case_id", "dice", "hd95"]]
disc = disc.drop_duplicates("case_id")
two = two.merge(disc, on="case_id", how="left")


def slope36(df, col):
    g36 = df.groupby(["shape", "A", "h", "lambda_target"], as_index=False)[col].median()
    ss = []
    for _, g in g36.groupby(["shape", "A", "h"]):
        if len(g) < 3:
            continue
        ss.append(np.polyfit(np.log(g.lambda_target.values), np.log(g[col].values), 1)[0])
    return np.array(ss)


def pairs_two(df, col):
    rows = []
    for cfg, g in df.groupby(["shape", "A", "h", "phase_x", "phase_y", "psi"]):
        for l1, l2 in [(8, 4), (16, 8), (16, 4), (32, 16), (32, 8), (32, 4)]:
            a = g[g.lambda_target == l1]
            b = g[g.lambda_target == l2]
            if len(a) == 0 or len(b) == 0:
                continue
            ra, rb = a.iloc[0], b.iloc[0]
            if abs(ra.dice - rb.dice) <= 0.005 and abs(ra.hd95 - rb.hd95) <= 0.25:
                rows.append((cfg, l1, l2, rb[col] / ra[col]))
    return pd.DataFrame(rows, columns=["cfg", "ls", "ll", "ratio"])


fixed = two[np.isclose(two.sigma, 1.5)]
best = two.sort_values("mae_eta").groupby("case_id", as_index=False).first()
for tag, df in [("固定 1.5 mm", fixed), ("逐例最优", best)]:
    for col in ("mae_eta", "mae0"):
        s = slope36(df, col)
        p = pairs_two(df, col)
        print(f"  {tag} {col}: 斜率中位 {np.median(s):.3f}, 配对中位比 {p.ratio.median():.2f} "
              f"(n={len(p)})")
print("  固定 1.5 mm 各波长中位 MAE：")
for lam in (32.0, 16.0, 8.0, 4.0):
    g = fixed[fixed.lambda_target == lam]
    print(f"    lambda={lam:>4.0f}: Γη {g.mae_eta.median():.4f}  Γ0 {g.mae0.median():.4f}")

print("=" * 78)
print("K. 分层尺度图（ε=0.01）")
st = pd.read_csv(RUNS / "scalemapstrat_20261216_113622" / "summary_xi.csv")
print(st[np.isclose(st.eps, 0.01)].round(3).to_string(index=False))
rc = pd.read_csv(RUNS / "scalemapstrat_20261216_113622" / "replica_check.csv")
w = rc.pivot(index="patient", columns="n_replica", values="sigma_0.01")
d = w[24] - w[8]
print(f"  8 对 24 份副本：中位差 {d.median():.3f}, IQR {d.quantile(.25):.3f}-{d.quantile(.75):.3f}, "
      f"最大 {d.abs().max():.3f}")
lc = pd.read_csv(RUNS / "scalemapstrat_20261216_113622" / "level_counts.csv")
print("  首次达标锚点计数:", dict(zip(lc.sigma_first, lc.n_anchor)))

print("=" * 78)
print("L. 观察者失败规则敏感性（Dice ≥ 0.70）")
obs = pd.read_csv(RUNS / "observers_20261216_101756" / "observers.csv")
dcols = ["dice_0", "dice_0.5", "dice_1", "dice_1.5", "dice_2"]
vals = obs[dcols].values
print(f"  Dice<0.70: {int((vals < 0.70).sum())}/{vals.size} 个设置, "
      f"{int((obs[dcols] < 0.70).any(axis=1).sum())} 例")
of = pd.read_csv(RUNS / "observers_filt_20261216_114448" / "summary.csv")
print(of.round(3).to_string(index=False))

print("=" * 78)
print("M. 自身带宽处的结构保留率")
rj = pd.read_csv(RUNS / "retention_joint_20261216_113901" / "points.csv")
print(f"  n={len(rj)}, sigma 中位 {rj.sigma.median():.3f}, "
      f"幅度保留 {rj.amp_ret.median():.4f} "
      f"[{rj.amp_ret.quantile(.25):.4f}, {rj.amp_ret.quantile(.75):.4f}], "
      f"峰保留 {rj.peak_ret.median():.4f} "
      f"[{rj.peak_ret.quantile(.25):.4f}, {rj.peak_ret.quantile(.75):.4f}]")
print(f"  幅度保留范围 {rj.amp_ret.min():.4f}-{rj.amp_ret.max():.4f}")

print("=" * 78)
print("N. 带宽下限规则敏感性（0.75 倍像素间距）")
anc2 = pd.read_parquet(RUNS / "scalemap_20261216_093714" / "anchors.parquet")
pat2 = pd.read_csv(RUNS / "scalemap_20261216_093714" / "patients.csv").set_index("patient")
SIG8 = np.array([1, 1.5, 2, 3, 4, 6, 8])
for rule in ("all", "0.75h"):
    vals = []
    for pid, g in anc2.groupby("patient"):
        sd = g[[f"sd_{x:g}" for x in SIG8]].median().values.astype(float)
        if rule == "0.75h":
            sd = np.where(SIG8 >= 0.75 * pat2.loc[pid, "spacing_mm"], sd, np.nan)
        ok = np.isfinite(sd) & (sd > 0)
        if ok.sum() < 3:
            vals.append(np.nan)
            continue
        f = PchipInterpolator(np.log(SIG8[ok]), np.log(sd[ok]), extrapolate=False)
        gg = np.exp(np.linspace(np.log(SIG8[ok][0]), np.log(SIG8[ok][-1]), 400))
        vv = np.exp(f(np.log(gg)))
        m = 1.959964 * vv <= 0.01
        vals.append(float(gg[np.argmax(m)]) if m.any() else np.inf)
    v = np.array(vals, float)
    fin = np.isfinite(v)
    print(f"  {rule}: n={fin.sum()} 中位 {np.median(v[fin]):.3f} "
          f"IQR {np.percentile(v[fin],25):.3f}-{np.percentile(v[fin],75):.3f}")

print("  实际波长敏感性：")
for col in ("mae_eta", "mae0"):
    g36 = best.groupby(["shape", "A", "h", "lambda_eff"], as_index=False)[col].median()
    ss = [np.polyfit(np.log(g.lambda_eff.values), np.log(g[col].values), 1)[0]
          for _, g in g36.groupby(["shape", "A", "h"]) if len(g) >= 3]
    print(f"    {col}: 斜率中位 {np.median(ss):.3f}")
r = (best.lambda_eff - best.lambda_target).abs() / best.lambda_target
print(f"    |λeff-λ|/λ 中位 {r.median():.3f}, 最大 {r.max():.3f}")

print("  插值留一档检验：")
base, shifts = [], []
for pid, g in anc2.groupby("patient"):
    sd = g[[f"sd_{x:g}" for x in SIG8]].median().values.astype(float)
    b = None
    for _ in [0]:
        ok = np.isfinite(sd) & (sd > 0)
        f = PchipInterpolator(np.log(SIG8[ok]), np.log(sd[ok]), extrapolate=False)
        gg = np.exp(np.linspace(np.log(SIG8[ok][0]), np.log(SIG8[ok][-1]), 400))
        vv = np.exp(f(np.log(gg)))
        m = 1.959964 * vv <= 0.01
        b = float(gg[np.argmax(m)]) if m.any() else np.inf
    base.append(b)
    for drop in (4.0, 6.0):
        sd2 = sd.copy()
        sd2[SIG8 == drop] = np.nan
        ok = np.isfinite(sd2) & (sd2 > 0)
        f = PchipInterpolator(np.log(SIG8[ok]), np.log(sd2[ok]), extrapolate=False)
        gg = np.exp(np.linspace(np.log(SIG8[ok][0]), np.log(SIG8[ok][-1]), 400))
        vv = np.exp(f(np.log(gg)))
        m = 1.959964 * vv <= 0.01
        r = float(gg[np.argmax(m)]) if m.any() else np.inf
        if np.isfinite(b) and np.isfinite(r):
            shifts.append(r - b)
sh = np.array(shifts)
print(f"    中位 {np.median(sh):.3f}, IQR {np.percentile(sh,25):.3f}-{np.percentile(sh,75):.3f}, "
      f"最大绝对 {np.abs(sh).max():.3f}")

print("=" * 78)
print("O. 外部读者（QUBIQ 肾脏 CT）")
k = pd.read_csv(RUNS / "qubiq_kidney_20261216_125929" / "cases.csv")
print(f"  n={len(k)}, Dice 中位 {k.dice_12.median():.3f} "
      f"({k.dice_12.min():.3f}-{k.dice_12.max():.3f})")
print(f"  kappa 中位 {k.kappa_med.median():.4f}, SD(1.5) {k['sd_1.5'].median():.4f}, "
      f"比值 {k['sd_1.5'].median()/k.kappa_med.median():.2f}")
v02 = k["stab_0.02"].replace(np.inf, np.nan).dropna()
print(f"  0.02 带宽 中位 {v02.median():.2f} IQR {v02.quantile(.25):.2f}-{v02.quantile(.75):.2f}, "
      f"未达标 {int(np.isinf(k['stab_0.02']).sum())}")
print(f"  0.01 未达标 {int(np.isinf(k['stab_0.01']).sum())}/{len(k)}, "
      f"达标者中位 {k['stab_0.01'].replace(np.inf, np.nan).median():.2f}")

print("=" * 78)
print("P. 共同支撑下的双真值（第三轮）")
cm = pd.read_csv(RUNS / "E1common_20261217_064851" / "cases.csv")
cm["cfg"] = cm.observation.map(lambda s: "|".join(p for p in s.split("|") if not p.startswith("lam")))
qual = pd.read_csv(RUNS / "E1_20261216_054557" / "cases.csv")[["case_id", "dice", "hd95"]]
qual = qual.drop_duplicates("case_id")
cm = cm.merge(qual, left_on="observation", right_on="case_id")
idx = cm.set_index(["observation", "sigma"])
sel_e = cm.loc[cm.groupby("observation").eta.idxmin()][["observation", "sigma"]]
sel_o = cm.loc[cm.groupby("observation").original.idxmin()][["observation", "sigma"]]


def picked(sel, col):
    return idx.loc[list(zip(sel.observation, sel.sigma)), col].set_axis(sel.observation)


fx = cm[np.isclose(cm.sigma, 1.5)].set_index("observation")
tab = pd.DataFrame({
    "fixed_eta": fx.eta, "fixed_orig": fx.original,
    "by_eta_eta": picked(sel_e, "eta"), "by_eta_orig": picked(sel_e, "original"),
    "by_orig_eta": picked(sel_o, "eta"), "by_orig_orig": picked(sel_o, "original"),
}).join(cm[["observation", "cfg", "wave", "dice", "hd95"]]
        .drop_duplicates("observation").set_index("observation"))
RNG2 = np.random.default_rng(20261217)


def pair_series(col):
    rows = []
    for cfg, g in tab.groupby("cfg"):
        for l1, l2 in [(8, 4), (16, 8), (16, 4), (32, 16), (32, 8), (32, 4)]:
            a, b = g[g.wave == l1], g[g.wave == l2]
            if len(a) == 1 and len(b) == 1:
                ra, rb = a.iloc[0], b.iloc[0]
                if abs(ra.dice - rb.dice) <= 0.005 and abs(ra.hd95 - rb.hd95) <= 0.25:
                    rows.append((cfg, rb[col] / ra[col]))
    return pd.DataFrame(rows, columns=["cfg", "ratio"])


for col in ["fixed_eta", "fixed_orig", "by_eta_eta", "by_eta_orig", "by_orig_eta", "by_orig_orig"]:
    p = pair_series(col)
    gs = [g.ratio.values for _, g in p.groupby("cfg")]
    meds = [np.median(np.concatenate([gs[i] for i in RNG2.integers(0, len(gs), len(gs))]))
            for _ in range(20000)]
    print(f"  {col}: n={len(p)} median {np.median(np.concatenate(gs)):.3f} "
          f"[{np.percentile(meds, 2.5):.3f}, {np.percentile(meds, 97.5):.3f}]")
an = pd.read_csv(RUNS / "E1common_20261217_064851" / "anchors.csv")
print(f"  共同锚点 中位 {an.n_common.median():.0f}（全部 {an.n_total.median():.0f}），"
      f"最小 {an.n_common.min()}")

print("=" * 78)
print("Q. 副本数与组成拆分（12 例）")
cp = pd.read_csv(RUNS / "composition_20261217_064157" / "paired.csv")
print(cp.round(3).to_string(index=False))

print("=" * 78)
print("R. 自身带宽处重新估计的保留率")
re_ = pd.read_csv(RUNS / "retention_exact_20261217_064706" / "patients.csv")
print(f"  n={len(re_)}, 自身带宽 {re_.sigma_self.min():.2f}-{re_.sigma_self.max():.2f} mm")
for c in ("amp_ret_46", "peak_ret_46", "amp_ret_self", "peak_ret_self"):
    print(f"  {c}: median {re_[c].median():.4f} "
          f"[{re_[c].quantile(.25):.4f}, {re_[c].quantile(.75):.4f}], "
          f"range {re_[c].min():.4f}-{re_[c].max():.4f}")
print(f"  峰数不同（4.6 vs 自身）: {int((re_['peaks_self'] != re_['peaks_4.6']).sum())} 例")

print("=" * 78)
print("S. 肾脏参考轮换")
kr = pd.read_csv(RUNS / "qubiq_kidney_rot_20261217_064318" / "cases.csv")
print(f"  病例 {kr.case.nunique()}, 参考 {kr.ref.nunique()}, Dice 中位 {kr.dice_med.median():.3f}")
print(f"  共同锚点中位 {kr.n_common.median():.0f} / 全部 {kr.n_total.median():.0f}")
for eps in ("0.005", "0.01", "0.02", "0.04"):
    rc = kr[kr[f"state_{eps}"] == "reached"]
    print(f"  eps={eps}: 达标 {len(rc)}/60, 按参考 "
          f"{rc.groupby('ref').size().to_dict()}, 中位 "
          f"{rc[f'stab_{eps}'].median():.2f}")
print(f"  SD(1.5) 中位 {kr['sd_1.5'].median():.4f} 像素^-1")

print("=" * 78)
print("T. 物理尺度审计")
sa = pd.read_csv(RUNS / "scale_audit_20261217_065731" / "acdc.csv")
sk = pd.read_csv(RUNS / "scale_audit_20261217_065731" / "kidney.csv")
print(f"  ACDC 单位码 {sa.unit.value_counts().to_dict()}, 间距 "
      f"{sa.h_row.min():.3f}-{sa.h_row.max():.3f} mm, 中位 {sa.h_row.median():.3f}")
print(f"  图像/标签同形 {int(sa.same_shape.sum())}/{len(sa)}, 同仿射 {int(sa.same_affine.sum())}/{len(sa)}")
print(f"  QUBIQ 单位码 {sk.unit.value_counts().to_dict()}, zooms {sorted(set(sk.zooms))}")

print("=" * 78)
print("U. 等副本数的分层（每层 24 份）")
x24 = pd.read_csv(RUNS / "scalemap_xi24_20261217_065456" / "patients.csv")
for eps in ("0.005", "0.01", "0.02", "0.04"):
    m = x24[f"cont_mix_{eps}"].median()
    vals = []
    for tag in ("xi1.5", "xi3", "xi6"):
        vals.append(f"{x24[f'cont_{tag}_{eps}'].median():.2f}")
    print(f"  eps={eps}: mix {m:.2f}; single {', '.join(vals)}")
print("  mix 0.01 median %.3f IQR %.3f-%.3f" % (
    x24["cont_mix_0.01"].median(), x24["cont_mix_0.01"].quantile(.25),
    x24["cont_mix_0.01"].quantile(.75)))
