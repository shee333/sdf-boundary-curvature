#!/usr/bin/env python3
"""M0–M5 横向对比实验 A：解析基准。

复用 E1 的观测构造（形状、振幅、波长、像素间距、相位），对每个配置在同一
扰动掩膜上运行六种曲率估计器，扫描各自的尺度参数，记录：
  - MAE / RMSE / bias 相对扰动后连续真值 Γη（共同有效锚点）
  - 幅度保留率 (p95−p5)_est / (p95−p5)_truth
  - 峰数保留率 peaks_est / peaks_truth
  - 有效锚点比例、单掩膜耗时

尺度参数按方法各自定义（mm）：
  M0 无；M1 σ；M2 样条节点间距；M3 高斯权重 σ；M4 圆盘半径 r；M5 局部半窗宽 w
因此跨方法比较只沿各自的完整误差-参数曲线，row 中同时给出参数值。

用法：python3 scripts/run_methods_analytic.py [h_grid csv] [max_configs]
输出：runs/methods_analytic_<stamp>/cases.csv、summary.csv、manifest.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import Grid, evaluate, experiment, methods, shapes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / f"methods_analytic_{time.strftime('%Y%m%d_%H%M%S')}"

SHAPES = {
    "circle20": lambda: shapes.Circle(20.0, center=(40.0, 40.0)),
    "ellipse30x18": lambda: shapes.Ellipse(30.0, 18.0, angle=0.0, center=(40.0, 40.0)),
    "flower4": lambda: shapes.Flower(20.0, 0.06, 4, center=(40.0, 40.0)),
}
AMPLITUDES = (0.5, 1.0)
LAMBDAS = (4.0, 8.0, 16.0, 32.0)
PHASES = ((0.0, 0.0), (0.5, 0.5))

PARAMS = {
    "M0": [0.0],
    "M1": [0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0],
    "M2": [0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0],
    "M3": [0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0],
    "M4": [2.0, 3.0, 4.0, 6.0, 8.0, 10.0],
    "M5": [0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0],
}
PROM = 0.01


def peak_count(k: np.ndarray) -> int:
    if not np.isfinite(k).any():
        return 0
    kk = np.where(np.isfinite(k), k, 0.0)
    pk, _ = find_peaks(kk, prominence=PROM)
    return int(len(pk))


def run_one(args):
    sname, A, lam, h, (px, py) = args
    clean = SHAPES[sname]()
    L = clean.perimeter()
    m = max(1, int(round(L / lam)))
    lam_eff = L / m
    grid = Grid(int(np.ceil(80.0 / h)), int(np.ceil(80.0 / h)), (h, h),
                origin=(px * h, py * h))
    eta = shapes.integer_cycle_eta(A, m, phase=0.0)
    case, aux = experiment.build_case(
        clean, eta, grid, sigmas=(1.5,),
        case_id=f"{sname}|A{A}|lam{lam}|h{h}|p{px}_{py}",
        meta={"shape": sname, "A": A, "lambda_target": lam, "lambda_eff": lam_eff,
              "m": m, "h": h, "phase_x": px, "phase_y": py})
    mask = aux["mask"]
    ref_pts = np.asarray(aux["ref_pts"], float)
    ring = aux["ring"]
    est_s = case.est_s
    ref_k = case.ref_kappa
    amp_ref = float(np.percentile(ref_k, 95) - np.percentile(ref_k, 5))
    pk_ref = peak_count(ref_k)
    mm = experiment.mask_metrics(aux["mask"], clean.rasterize(grid), grid)

    rows = []
    for method in methods.METHODS:
        prep = {}
        for param in PARAMS[method]:
            t0 = time.perf_counter()
            est = methods.estimate_mask(mask, grid, method, param, prepared=prep)
            dt = time.perf_counter() - t0
            mapp, audit = evaluate.map_to_estimate(
                ref_pts, ring.points, est_s, {"k": est["kappa"]}, est["valid"])
            err = evaluate.paired_errors(mapp["k"], ref_k, mapp["valid"])
            ok = mapp["valid"] & np.isfinite(mapp["k"])
            if ok.sum() >= 5:
                kk = mapp["k"][ok]
                amp = float(np.percentile(kk, 95) - np.percentile(kk, 5))
                amp_ret = amp / amp_ref if amp_ref > 0 else np.nan
                n_pk = peak_count(kk)
                pk_ret = n_pk / pk_ref if pk_ref > 0 else np.nan
            else:
                amp_ret = pk_ret = np.nan
            rows.append(dict(
                case_id=case.case_id, shape=sname, A=A, lambda_target=lam, lambda_eff=lam_eff,
                h=h, phase=f"{px}_{py}", method=method, param=float(param),
                **{k: err[k] for k in ("n_total", "n_valid", "valid_frac", "mae", "rmse", "bias", "max_abs")},
                amp_ret=amp_ret, peak_ret=pk_ret, n_peaks=n_pk if ok.sum() >= 5 else 0,
                n_peaks_ref=pk_ref, amp_ref=amp_ref, time_s=dt,
                dice=mm["dice"], hd95=mm["hd95"], assd=mm["assd"],
                offset_max=audit["offset_max"]))
    return rows


def main():
    hs = [1.0, 1.5]
    if len(sys.argv) > 1:
        hs = [float(x) for x in sys.argv[1].split(",")]
    maxc = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
    cfg = [(s, A, lam, h, ph) for s in SHAPES for A in AMPLITUDES
           for lam in LAMBDAS for h in hs for ph in PHASES][:maxc]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"configs: {len(cfg)}", flush=True)
    from multiprocessing import Pool

    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, cfg, chunksize=1), 1):
            rows.extend(r)
            if k % 10 == 0 or k == len(cfg):
                print(f"[{k}/{len(cfg)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cases.csv", index=False)
    df.to_parquet(OUT / "cases.parquet")
    # 汇总：每方法在最优参数下的中位 MAE 与波长标度
    best = (df[df.valid_frac >= 0.5]
            .sort_values("mae")
            .groupby(["case_id", "method"], as_index=False).first())
    best.to_csv(OUT / "best_per_case.csv", index=False)
    lines = []
    for meth in methods.METHODS:
        b = best[best.method == meth]
        lines.append(f"{meth} n={len(b)}: MAE median {b.mae.median():.4f}, "
                     f"valid {b.valid_frac.median():.2f}, log10(MAE)~log10(lam): "
                     f"{np.polyfit(np.log10(b.lambda_target), np.log10(b.mae.clip(1e-9)), 1)[0]:.2f}")
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "methods_analytic", "params": PARAMS,
         "shapes": list(SHAPES), "amplitudes": list(AMPLITUDES),
         "lambdas": list(LAMBDAS), "h": hs, "phases": PHASES,
         "n_configs": len(cfg), "prominence": PROM}, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
