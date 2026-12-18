#!/usr/bin/env python3
"""v10 双参考主表：同一批配置整块重抽下两列（Γη 与 Γ0）的配对差。

对 dual_ref_20261217_122216/pairs.csv 中每一行选尺方式，用同一批配置重抽
计算 median(Γη) − median(Γ0) 的 95% 区间；并核对两列使用同一批配对。
输出：runs/v10_pairdiff_<stamp>/summary.csv
"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / f"v10_pairdiff_{time.strftime('%Y%m%d_%H%M%S')}"
PAIRS = ROOT / "runs" / "dual_ref_20261217_122216" / "pairs.csv"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(PAIRS)
    cfg = p["cfg"].values
    u = pd.unique(cfg)
    idx_by = {c: np.where(cfg == c)[0] for c in u}
    rows = []
    rng = np.random.default_rng(11)
    picks = [rng.integers(0, len(u), len(u)) for _ in range(20000)]
    for row, (a, b) in {"fixed 1.5 mm": ("fix_eta", "fix_orig"),
                        "selected by Γη": ("be_eta", "be_orig"),
                        "selected by Γ0": ("bo_eta", "bo_orig"),
                        "fixed 1.5 mm (1.5-mm-valid)": ("v15_eta", "v15_orig")}.items():
        xa, xb = p[a].values, p[b].values
        d = np.empty(20000)
        for k, pick in enumerate(picks):
            ia = np.concatenate([idx_by[u[i]] for i in pick])
            d[k] = np.median(xa[ia]) - np.median(xb[ia])
        rows.append(dict(row=row, n_pairs=len(p), n_cfg=len(u),
                         median_eta=float(np.median(xa)), median_orig=float(np.median(xb)),
                         diff_median=float(np.median(xa) - np.median(xb)),
                         ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5))))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    print("->", OUT)


if __name__ == "__main__":
    main()
