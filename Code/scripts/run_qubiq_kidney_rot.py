#!/usr/bin/env python3
"""肾脏外部读者的参考轮换与分母记账。

第二轮只用第 1 份标注作锚点。本脚本轮换三份标注作参考（ref1/ref2/ref3），
其余两份映射到同一弧长，只在三者共同有效的锚点上取样本 SD；逐档记录
总锚点、共同有效锚点、失败原因与病例数，并分别统计达标、可计算未达标、
不可计算。另给出三对 Dice 的病例内中位与跨病例中位。

输出：runs/qubiq_kidney_rot_<stamp>/{cases.csv, summary.txt, levels.csv}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import Grid, evaluate, geometry, sdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data" / "QUBIQ" / "kidney" / "Training"
OUT = ROOT / "runs" / f"qubiq_kidney_rot_{time.strftime('%Y%m%d_%H%M%S')}"
SIGMAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
Z = 1.959964
EPS = (0.005, 0.01, 0.02, 0.04)


def root_from_sd(sd, eps):
    ok = np.isfinite(sd) & (sd > 0)
    if ok.sum() < 3:
        return np.nan
    f = PchipInterpolator(np.log(np.asarray(SIGMAS)[ok]), np.log(sd[ok]), extrapolate=False)
    g = np.exp(np.linspace(np.log(np.asarray(SIGMAS)[ok][0]),
                           np.log(np.asarray(SIGMAS)[ok][-1]), 400))
    v = np.exp(f(np.log(g)))
    m = Z * v <= eps
    return float(g[np.argmax(m)]) if m.any() else np.inf


def estimate(mask, grid, pts, nrm):
    ring = sdf.main_ring(sdf.extract_rings(mask, grid))
    F = sdf.signed_edt(mask, grid)
    pp, nn, sp = sdf.anchors(ring, 0.5)
    out = {}
    for sg in SIGMAS:
        b = geometry.estimate_curve(F, grid, pp, nn, sg)
        mapp, _ = evaluate.map_to_estimate(pts, ring.points, sp,
                                           {"k": b["kappa"]}, b["valid"])
        out[sg] = mapp["k"]
    return out


def run_case(cdir: Path):
    import nibabel as nib
    name = cdir.name
    segs = sorted(cdir.glob("task01_seg*.nii.gz"))
    if len(segs) != 3:
        return []
    masks = [np.asanyarray(nib.load(p).dataobj).squeeze() > 0 for p in segs]
    grid = Grid(masks[0].shape[0], masks[0].shape[1], (1.0, 1.0))
    dices = [evaluate.dice(masks[i], masks[j]) for i in range(3) for j in range(i + 1, 3)]
    rows = []
    for r in range(3):
        ref = masks[r]
        ring0 = sdf.main_ring(sdf.extract_rings(ref, grid))
        pts, nrm, _ = sdf.anchors(ring0, 0.5)
        N = len(pts)
        est = [estimate(m, grid, pts, nrm) for m in masks]
        # 三份共同有效
        common = np.ones(N, bool)
        for e in est:
            for sg in SIGMAS:
                common &= np.isfinite(e[sg])
        row = dict(case=name, ref=f"ref{r+1}", n_total=N, n_common=int(common.sum()),
                   dice_med=float(np.median(dices)))
        for sg in SIGMAS:
            K = np.vstack([e[sg][common] for e in est])
            row[f"sd_{sg:g}"] = float(np.median(np.nanstd(K, axis=0, ddof=1))) if common.sum() > 1 else np.nan
        sd = np.array([row[f"sd_{sg:g}"] for sg in SIGMAS])
        for eps in EPS:
            b = root_from_sd(sd, eps)
            row[f"stab_{eps:g}"] = b
            row[f"state_{eps:g}"] = ("reached" if np.isfinite(b) else
                                     ("unreached" if np.isinf(b) else "not_computable"))
        rows.append(row)
    return rows


def main():
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for d in DATA.glob("case*") if d.is_dir())
    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for r in pool.imap_unordered(run_case, dirs, chunksize=1):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cases.csv", index=False)

    lines = [f"cases={df.case.nunique()}, refs=3, Dice 中位 {df.dice_med.median():.3f}", ""]
    lv = []
    for eps in EPS:
        for state in ("reached", "unreached", "not_computable"):
            n = int((df[f"state_{eps:g}"] == state).sum())
            lv.append(dict(eps=eps, state=state, n=n))
        sub = df[df[f"state_{eps:g}"] == "reached"]
        lines.append(f"eps={eps:g}: reached {len(sub)}, "
                     f"unreached {int((df[f'state_{eps:g}']=='unreached').sum())}, "
                     f"nan {int((df[f'state_{eps:g}']=='not_computable').sum())}, "
                     f"reached median {sub[f'stab_{eps:g}'].median():.2f} "
                     f"IQR {sub[f'stab_{eps:g}'].quantile(.25):.2f}-{sub[f'stab_{eps:g}'].quantile(.75):.2f}")
    pd.DataFrame(lv).to_csv(OUT / "levels.csv", index=False)
    # 按病例先取三参考中位，再跨病例
    per_case = df.groupby("case")[[f"stab_{e:g}" for e in EPS]].median()
    lines.append("")
    for eps in EPS:
        v = per_case[f"stab_{eps:g}"].replace(np.inf, np.nan).dropna()
        lines.append(f"per-case median over refs, eps={eps:g}: n={len(v)}, "
                     f"median {v.median():.2f}, IQR {v.quantile(.25):.2f}-{v.quantile(.75):.2f}")
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "qubiq kidney reference rotation", "refs": 3,
         "sigmas": list(SIGMAS), "spacing": "1 mm (header pixdim; unit code unspecified)"},
        indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
