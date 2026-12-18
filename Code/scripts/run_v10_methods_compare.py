#!/usr/bin/env python3
"""跨方法比较（100 例）：M1 与 M3 在同一批 24 份副本、按病例配对。

输入：methods_acdc100_20261217_134414/curves.csv（每例每方法每参数的 U、
amp_abs、amp_ret、peaks、peak_ret）
输出：runs/v10_methods_compare_<stamp>/{selected.csv, summary.txt}
对每个 ε：对每位患者、每种方法选最小的参数使 U≤ε；记录未达标（8/10 mm
仍 >ε）、选到的参数、该参数下的绝对幅度与峰数以及相对本方法 1.5 mm 的
保留率；患者级配对比较（同一 ε 下两方法都达标者）。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "methods_acdc100_20261217_134414" / "curves.csv"
OUT = ROOT / "runs" / f"v10_methods_compare_{time.strftime('%Y%m%d_%H%M%S')}"
EPS = (0.005, 0.01, 0.02, 0.04)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RUN)
    rows = []
    for e in EPS:
        for (pid, m), g in df.groupby(["patient", "method"]):
            g = g.sort_values("param")
            ok = g[g.U <= e]
            if len(ok) == 0:
                rows.append(dict(eps=e, patient=pid, method=m, reached=False, param=np.nan,
                                 U=np.nan, amp_abs=np.nan, amp_ret=np.nan, peaks=np.nan, peak_ret=np.nan))
            else:
                r = ok.iloc[0]
                rows.append(dict(eps=e, patient=pid, method=m, reached=True, param=r.param,
                                 U=r.U, amp_abs=r.amp_abs, amp_ret=r.amp_ret, peaks=r.peaks,
                                 peak_ret=r.peak_ret))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "selected.csv", index=False)
    rng = np.random.default_rng(20261217)
    lines = ["跨方法比较（100 例，M1 vs M3；同一批 24 份副本）", ""]
    for e in EPS:
        sub = S[S.eps == e]
        for m in ("M1", "M3"):
            g = sub[sub.method == m]
            ok = g[g.reached]
            lines.append(f"eps={e:g} {m}: reached {int(g.reached.sum())}/100, unreached {int((~g.reached).sum())}, "
                         f"param median {ok.param.median():.2f} IQR {ok.param.quantile(.25):.2f}-{ok.param.quantile(.75):.2f}, "
                         f"U median {ok.U.median():.4f}, amp_abs {ok.amp_abs.median():.4f}, amp_ret {ok.amp_ret.median():.3f}, "
                         f"peaks {ok.peaks.median():.1f}, peak_ret {ok.peak_ret.median():.3f}")
        a = sub[sub.method == "M1"].set_index("patient")
        b = sub[sub.method == "M3"].set_index("patient")
        both = a.reached & b.reached
        for col in ("amp_abs", "amp_ret", "peaks", "peak_ret", "param"):
            x = a.loc[both, col].values; y = b.loc[both, col].values
            if len(x) == 0:
                continue
            idx = rng.integers(0, len(x), size=(5000, len(x)))
            md = np.median(x[idx] - y[idx], axis=1)
            lines.append(f"  paired (n={int(both.sum())}) {col}: M1−M3 median {np.median(x-y):.4f} "
                         f"[{np.percentile(md,2.5):.4f}, {np.percentile(md,97.5):.4f}], "
                         f"M1 {np.median(x):.4f} vs M3 {np.median(y):.4f}")
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print("->", OUT)


if __name__ == "__main__":
    main()
