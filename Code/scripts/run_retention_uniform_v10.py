#!/usr/bin/env python3
"""统一带宽 4.65 mm（v10 主结果 ε=0.01 的中位带宽）处直接重新估计的保留率。"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import find_peaks
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import geometry, io_cmr, sdf
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "ACDC" / "training"
OUT = ROOT / "runs" / f"retention_uniform_v10_{time.strftime('%Y%m%d_%H%M%S')}"
SIG_U = 4.65
PROM = 0.01
def ap(k):
    kk = np.where(np.isfinite(k), k, 0.0)
    a = float(np.nanpercentile(k, 95) - np.nanpercentile(k, 5))
    pk, _ = find_peaks(kk, prominence=PROM)
    return a, int(len(pk))
def one(pdir):
    _, mask, grid, _ = io_cmr.load_acdc(pdir, "ED")
    ring = sdf.main_ring(sdf.extract_rings(mask, grid))
    F = sdf.signed_edt(mask, grid)
    pts, nrm, _ = sdf.anchors(ring, 0.5)
    out = {"patient": pdir.name}
    for tag, sg in [("15", 1.5), ("u", SIG_U)]:
        b = geometry.estimate_curve(F, grid, pts, nrm, sg)
        a, pk = ap(np.where(b["valid"], b["kappa"], np.nan))
        out[f"amp_{tag}"] = a; out[f"pk_{tag}"] = pk
    return out
if __name__ == "__main__":
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(DATA.glob("patient*"))
    with Pool(3) as pool:
        rows = [r for r in pool.imap_unordered(one, dirs) if r]
    d = pd.DataFrame(rows).sort_values("patient")
    d["amp_ret"] = d.amp_u / d.amp_15
    d["pk_ret"] = d.pk_u / d.pk_15
    d.to_csv(OUT / "patients.csv", index=False)
    print("n", len(d), "amp", round(d.amp_ret.median(),4), d.amp_ret.quantile(.25).round(4), d.amp_ret.quantile(.75).round(4),
          "pk", round(d.pk_ret.median(),4), d.pk_ret.quantile(.25).round(4), d.pk_ret.quantile(.75).round(4))
    (OUT / "manifest.json").write_text(json.dumps({"sigma_uniform": SIG_U, "prom": PROM, "n": len(d)}, indent=1))
    print("->", OUT)
