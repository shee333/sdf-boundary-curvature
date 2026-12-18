#!/usr/bin/env python3
"""联合评价框架的最小可行实验（查新决策用）。

数据全部来自既有存档，不生成新扰动、不改动任何已有运行：
  1. U(σ) = 1.96 × 患者内锚点标准差中位数
     - 观察者集合：observers_filt_20261216_114448（5 个 Otsu 预平滑设置，Dice≥0.70 过滤）
     - 合成扰动：scalemapstrat_20261216_113622/anchors.parquet（24 份副本，sd_all）
  2. R(σ) = 幅度保留率与局部峰保留率，相对 1.5 mm 带宽
     - retention_20261216_095300/patients.csv（100 例未扰动掩膜）

定义（按 next.md 3 节）：
  S(ε,ρ) = {σ : U(σ) ≤ ε, R(σ) ≥ ρ}
  R*(ε)  = max_{σ: U(σ) ≤ ε} R(σ)
  P_feasible(ε,ρ) = (1/N) Σ 1[S_i(ε,ρ) ≠ ∅]

同时在离散网格与连续插值（PCHIP，log σ 轴）两种口径下计算。
输出：runs/joint_framework_<stamp>/{summary.txt, p_feasible_*.csv, rstar_*.csv, curves.csv}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / f"joint_framework_{time.strftime('%Y%m%d_%H%M%S')}"
RUNS = ROOT / "runs"

SIG = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
EPS = (0.005, 0.01, 0.02, 0.04)
RHOS = (0.1, 0.2, 0.3, 0.5, 0.7)
Z = 1.959964


def load_observers():
    o = pd.read_csv(RUNS / "observers_filt_20261216_114448" / "observers_filt.csv")
    o = o[~o["excluded"].astype(bool)].copy()
    o = o.set_index("patient")
    return o


def load_synthetic():
    a = pd.read_parquet(RUNS / "scalemapstrat_20261216_113622" / "anchors.parquet")
    med = a.groupby("patient")[[f"sd_all_{s:g}" for s in SIG]].median()
    med.columns = [f"sd_{s:g}" for s in SIG]
    return med


def load_retention():
    r = pd.read_csv(RUNS / "retention_20261216_095300" / "patients.csv").set_index("patient")
    return r


def curves(obs_or_syn, ret, prefix):
    """返回 U(σ) 与 R(σ) 的患者×σ 宽表（只保留两表都有且可估的患者）。"""
    pats = obs_or_syn.index.intersection(ret.index)
    U = pd.DataFrame(index=pats, columns=[str(s) for s in SIG], dtype=float)
    Ramp = pd.DataFrame(index=pats, columns=[str(s) for s in SIG], dtype=float)
    Rpk = pd.DataFrame(index=pats, columns=[str(s) for s in SIG], dtype=float)
    for s in SIG:
        U[str(s)] = Z * obs_or_syn.loc[pats, f"sd_{s:g}"].astype(float)
        Ramp[str(s)] = ret.loc[pats, f"amp_{s:g}"] / ret.loc[pats, "amp_1.5"]
        Rpk[str(s)] = ret.loc[pats, f"peaks_{s:g}"] / ret.loc[pats, "peaks_1.5"].clip(lower=1)
    return U, Ramp, Rpk


def discrete_matrix(U, R):
    """U,R: (n_patient × n_sigma) -> P_feasible(eps, rho), R*(eps)."""
    M = np.zeros((len(EPS), len(RHOS)))
    Rstar = {}
    for a, e in enumerate(EPS):
        feas = U.values <= e
        any_feas = feas.any(axis=1)
        Rstar[e] = pd.Series(np.where(any_feas, np.nanmax(np.where(feas, R.values, -np.inf), axis=1), np.nan),
                             index=U.index)
        for b, rho in enumerate(RHOS):
            ok = (feas & (R.values >= rho)).any(axis=1)
            M[a, b] = ok.mean()
    return pd.DataFrame(M, index=EPS, columns=RHOS), Rstar


def continuous(U, R, eps_grid):
    """PCHIP on log σ: 对每位患者求 U(σ)=ε 的最小 σ 及该处的 R，返回 R*(ε) 与可行标记。"""
    n = len(U); out = {}
    logS = np.log(np.asarray(SIG))
    for e in eps_grid:
        rstar = np.full(n, np.nan)
        rstar_lo = np.full(n, np.nan)  # 若 U(1.5)<=ε 则 σ*=1.5
        feasible = np.zeros(n, bool)
        for i in range(n):
            u = U.values[i]; r = R.values[i]
            ok = np.isfinite(u) & (u > 0)
            if ok.sum() < 3:
                continue
            fu = PchipInterpolator(logS[ok], np.log(u[ok]), extrapolate=False)
            fr = PchipInterpolator(logS[ok], np.log(np.maximum(r[ok], 1e-12)), extrapolate=False)
            grid = np.exp(np.linspace(logS[0], logS[-1], 800))
            uu = np.exp(fu(np.log(grid)))
            mm = uu <= e
            if not mm.any():
                continue
            feasible[i] = True
            sstar = grid[np.argmax(mm)]
            rstar[i] = np.exp(fr(np.log(sstar)))
            rstar_lo[i] = rstar[i]
        out[e] = pd.DataFrame({"feasible": feasible, "rstar": rstar}, index=U.index)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    obs = load_observers()
    syn = load_synthetic()
    ret = load_retention()

    results = {}
    lines = ["联合评价框架：基于既有存档的最小可行实验", ""]
    for name, src in (("observer", obs), ("synthetic", syn)):
        U, Ramp, Rpk = curves(src, ret, name)
        # 单调性检查
        mono_u = ((U.values[:, 1:] - U.values[:, :-1]) > 0).mean()
        mono_a = ((Ramp.values[:, 1:] - Ramp.values[:, :-1]) > 0).mean()
        lines.append(f"== {name}: n={len(U)}")
        lines.append(f"  U 随 σ 上升的比例 {mono_u:.3f}（应为 0）；幅度保留随 σ 上升的比例 {mono_a:.3f}")
        for metric, R in (("amplitude", Ramp), ("peaks", Rpk)):
            M, Rstar = discrete_matrix(U, R)
            cont = continuous(U, R, EPS)
            M.to_csv(OUT / f"p_feasible_{name}_{metric}_discrete.csv")
            # 汇总 R*(ε)
            rs = []
            for e in EPS:
                v = Rstar[e].dropna()
                cv = cont[e]["rstar"].dropna()
                rs.append(dict(eps=e, n_infeasible=int(Rstar[e].isna().sum()),
                               discrete_median=v.median() if len(v) else np.nan,
                               discrete_q25=v.quantile(.25) if len(v) else np.nan,
                               discrete_q75=v.quantile(.75) if len(v) else np.nan,
                               cont_median=cv.median() if len(cv) else np.nan,
                               cont_q25=cv.quantile(.25) if len(cv) else np.nan,
                               cont_q75=cv.quantile(.75) if len(cv) else np.nan,
                               cont_n=int(cont[e]["feasible"].sum())))
                cont[e].to_csv(OUT / f"rstar_{name}_{metric}_{e}.csv")
            rs = pd.DataFrame(rs)
            rs.to_csv(OUT / f"rstar_{name}_{metric}_summary.csv", index=False)
            lines.append(f"  -- {metric}: P_feasible (discrete, rows eps; cols rho={RHOS})")
            lines.append(M.round(2).to_string())
            lines.append("  R*(ε):")
            lines.append(rs.round(3).to_string(index=False))
            # 连续网格的 P_feasible = P(R*>=rho)
            Mc = np.zeros((len(EPS), len(RHOS)))
            for a, e in enumerate(EPS):
                cv = cont[e]["rstar"].dropna()
                for b, rho in enumerate(RHOS):
                    Mc[a, b] = (cv >= rho).sum() / len(U)
            lines.append("  P_feasible (continuous, n=全部患者为分母):")
            lines.append(pd.DataFrame(Mc, index=EPS, columns=RHOS).round(2).to_string())
            results[f"{name}_{metric}_P_discrete"] = M.round(4).values.tolist()
            results[f"{name}_{metric}_P_cont"] = Mc.round(4).tolist()
            results[f"{name}_{metric}_rstar"] = rs.round(4).to_dict("records")
            # 保存 U、R 曲线
            U.to_csv(OUT / f"curves_U_{name}.csv")
            R.to_csv(OUT / f"curves_R_{name}_{metric}.csv")
        lines.append("")

    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "result.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))
    print("->", OUT)


if __name__ == "__main__":
    main()
