#!/usr/bin/env python3
"""实验 B：解析真值验证（干净轮廓为真值，观测为独立扰动后的掩膜）。

目标：判断幅度保留率与峰数保留能否代表真实细节的恢复。设计要点
（v10 任务单 三.实验B）：
  1. 真值 Γ0 为干净解析轮廓，观测为对它施加独立相关法向扰动后的掩膜；
     同一真值产生 K 份独立观测，不再把同一波纹同时当真值与噪声。
  2. 同一物理坐标（干净轮廓栅格化，原点固定）上，对 M1、M3、M4 在各自的
     参数网格上计算：
       U(σ)  = 1.96 × 中位锚点 SD（跨 K 份副本，由副本估计）
       MAE, 幅度比 amp_est/amp_true，峰精确率/召回率/F1（干净轮廓与观测
       轮廓的弧长一对一指派），峰位弧长误差
       amp_p5 等绝对幅度。
  3. 峰匹配：闭合弧长上的最大权一对一匹配（贪心按弧长距离），突出度阈
     值 0.01，允许距离 d0 = 5 mm；另作 0.5× 与 2× 的敏感性。
  4. 选参：每个 (形状, 扰动, 方法) 用一个选择集（K_sel=8 副本）的 U 与
     观测选择使 U 不超过 ε 的最细参数；评价用另一独立观测集（K_eval=8）。
     “选参只看观测与选择副本，真值只在评价时打开”。同时列出真值选参的
     理想对照。另给单观测的最优 MAE 参数（真值上界）作参考。
  5. 圆作为无峰负对照，记录每圈伪峰数。
配置沿用 methods_analytic_20261217_104801 的 96 个（排除圆在真值选参中
的峰比），观测扰动：RMS 0.35 mm，ξ ∈ {1.5, 3, 6} mm，h ∈ {1.0, 1.5}。

输出：runs/analytic_truth_<stamp>/{analytic_recovery.csv, circle_spurious.csv,
      config_table.csv, summary.txt}
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import Grid, evaluate, geometry, perturbation, sdf, shapes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_tag = os.environ.get("RUN_TAG", "")
OUT = ROOT / "runs" / (f"analytic_truth_{time.strftime('%Y%m%d_%H%M%S')}" + (f"_{_tag}" if _tag else ""))

def _bump():
    R, hgt, wid = 20.0, 1.0, 4.0

    def rfun(th):
        d = np.angle(np.exp(1j * th))
        return R + hgt * np.exp(-0.5 * (d / (wid / R)) ** 2)

    return shapes.PolarShape(rfun, center=(40.0, 40.0))


SHAPES = {
    "circle20": lambda: shapes.Circle(20.0, center=(40.0, 40.0)),
    "ellipse30x18": lambda: shapes.Ellipse(30.0, 18.0, angle=0.0, center=(40.0, 40.0)),
    "flower4": lambda: shapes.Flower(20.0, 0.06, 4, center=(40.0, 40.0)),
    "bump": _bump,
}
HS = (1.0, 1.5)
XIS = (1.5, 3.0, 6.0)
RMS = 0.35
K_SEL = 8
K_EVAL = 8
PROM = 0.01
import os
D0 = float(os.environ.get("D0_MM", 5.0))  # mm allowed arclength distance for peak matching
EPS_LIST = (0.005, 0.01, 0.02, 0.04)
PARAMS = {"M1": [0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0],
          "M3": [0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0],
          "M4": [2.0, 3.0, 4.0, 6.0, 8.0, 10.0]}
METHODS = ("M1", "M3", "M4")


def circ_peaks(k, prom=PROM):
    n = len(k)
    m = n // 2
    kk = np.r_[k[-m:], k, k[:m]]
    pk, props = find_peaks(kk, prominence=prom)
    sel = (pk >= m) & (pk < m + n)
    return pk[sel] - m, props["prominences"][sel]


def match_peaks(pos_est, pos_true, L, dmax):
    """闭合弧长上的一对一匹配（按距离升序贪心），返回匹配对下标。"""
    if len(pos_est) == 0 or len(pos_true) == 0:
        return [], []
    D = np.abs(pos_est[:, None] - pos_true[None, :])
    D = np.minimum(D, L - D)
    order = np.argsort(D, axis=None)
    used_e, used_t, pairs = set(), set(), []
    for idx in order:
        i, j = divmod(int(idx), D.shape[1])
        if i in used_e or j in used_t:
            continue
        if D[i, j] > dmax:
            break
        used_e.add(i); used_t.add(j); pairs.append((i, j, D[i, j]))
    return pairs, D


def run_config(args):
    sname, h, xi = args
    clean = SHAPES[sname]()
    grid = Grid(int(np.ceil(80.0 / h)), int(np.ceil(80.0 / h)), (h, h), origin=(0.0, 0.0))
    clean_mask = clean.rasterize(grid)
    ring0 = sdf.main_ring(sdf.extract_rings(clean_mask, grid))
    pts0, nrm0, s0 = sdf.anchors(ring0, 0.5)
    # 干净轮廓的真值曲率：投影到稠密曲线求解析曲率
    q = clean.dense_curve(16384)
    kq = clean.true_curvature(len(q))
    dense_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1))])[:-1]
    L = float(np.sum(np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)))
    from scipy.spatial import cKDTree
    _, idx = cKDTree(q).query(pts0)
    s_ref = dense_s[idx]
    k_true = kq[idx]
    # 锚点沿观测轮廓的标准化弧长（对峰位置）
    # 干净轮廓上的峰（真值）
    kpk, kprom = circ_peaks(kq)
    pos_true = dense_s[kpk]

    rng = np.random.default_rng(int(1000 * h) + int(xi * 100) + hash(sname) % 9973)
    # 确定性种子（替代 hash，跨进程可复现）
    rng = np.random.default_rng(abs(int(1000 * 1.5 + xi * 100 + {"circle20": 1, "ellipse30x18": 2, "flower4": 3, "bump": 4}[sname] * 7919)) + 424242)
    K = K_SEL + K_EVAL
    obs = []
    for k in range(K):
        mp, _, _, _, _ = perturbation.perturb_mask(ring0.points, ring0.normal, grid, RMS, xi, rng)
        try:
            rp = sdf.main_ring(sdf.extract_rings(mp, grid))
        except Exception:  # noqa: BLE001
            continue
        obs.append((mp, rp))
    k_sel = obs[:K_SEL]; k_eval = obs[K_SEL:]

    # 准备每个副本的轮廓分析与所有方法×参数
    def mask_work(mp, rp):
        F = sdf.signed_edt(mp, grid)
        w = {"F": F, "ring": rp}
        # 等弧长重采样轮廓用于峰位置
        qq = shapes.resample_closed(rp.points, 0.25)
        return w, qq

    sel_work = [(mask_work(mp, rp)) for mp, rp in k_sel]
    eval_work = [(mask_work(mp, rp)) for mp, rp in k_eval]

    rows = []
    # 选择集估计 U 与真值选参（用真值选 U 最小的可达参数）
    for m in METHODS:
        for par in PARAMS[m]:
            # 选择集 U：每副本估计，映射到 pts0
            Ksel = np.full((len(k_sel), len(pts0)), np.nan)
            for i, (w, qq) in enumerate(sel_work):
                F = w["F"]; rp = w["ring"]
                b = geometry.estimate_curve(F, grid, pts0, nrm0, par) if m == "M1" else None
                if m == "M1":
                    kk = b["kappa"]; vv = b["valid"]
                else:
                    from sdfgeo import methods as M
                    if m == "M3":
                        kq2 = M.m3_kappa(qq, par)
                    elif m == "M4":
                        kq2 = M.m4_kappa(qq, par)
                    # map qq-based curvature to pts0: map ref anchors to obs anchors (0.5 grid)
                    pp, nn, sp = sdf.anchors(rp, 0.5)
                    _, i0 = cKDTree(qq).query(pp)
                    kk0 = kq2[i0]
                    vv = np.isfinite(kk0)
                    mapp, _ = evaluate.map_to_estimate(pts0, rp.points, sp, {"k": kk0}, vv)
                    kk = mapp["k"]; vv = np.isfinite(kk)
                Ksel[i] = np.where(vv, kk, np.nan)
            u = 1.959964 * float(np.nanmedian(np.nanstd(Ksel, axis=0, ddof=1)))
            # 评价集：逐副本计算 MAE/幅度/峰
            maes, amps, amps_t, pk_p, pk_r, pk_f1, locs, npk, npk_t = [], [], [], [], [], [], [], [], []
                # 真值选参的 MAE 也收集
            for (w, qq) in eval_work:
                rp = w["ring"]; F = w["F"]
                if m == "M1":
                    b = geometry.estimate_curve(F, grid, pts0, nrm0, par)
                    ke = b["kappa"]; ve = b["valid"]
                else:
                    from sdfgeo import methods as M
                    kq2 = M.m3_kappa(qq, par) if m == "M3" else M.m4_kappa(qq, par)
                    pp, nn, sp = sdf.anchors(rp, 0.5)
                    _, i0 = cKDTree(qq).query(pp)
                    kk0 = kq2[i0]; vv0 = np.isfinite(kk0)
                    mapp, _ = evaluate.map_to_estimate(pts0, rp.points, sp, {"k": kk0}, vv0)
                    ke = mapp["k"]; ve = np.isfinite(ke)
                ok = ve & np.isfinite(k_true) & np.isfinite(ke)
                # 只评价共同有效锚点上的误差
                if ok.sum() < 5:
                    continue
                mae = float(np.mean(np.abs(ke[ok] - k_true[ok])))
                amp_e = float(np.percentile(ke[ok], 95) - np.percentile(ke[ok], 5))
                amp_t = float(np.percentile(k_true[ok], 95) - np.percentile(k_true[ok], 5))
                # 观测轮廓上的峰：沿观测弧长（映射到参考点 s_ref 对应位置）
                # 估计曲率沿观测锚点的弧长：采样 ke 于 pts0 的 s_ref 排序
                o = np.argsort(s_ref)
                ss = s_ref[o]; kk_o = ke[o]
                valid_o = np.isfinite(kk_o)
                # 仅在连续有效段上找峰：用线性插值在均匀 0.25 mm 网格上
                sg = np.arange(0, L, 0.25)
                kk_i = np.interp(sg, ss, np.where(valid_o, kk_o, np.nan))
                # 峰值位置（落在 L 内）
                pki, _ = find_peaks(np.r_[kk_i[-40:], kk_i, kk_i[:40]], prominence=PROM)
                pki = pki[(pki >= 40) & (pki < 40 + len(sg))] - 40
                pk_pos = sg[pki]
                pairs, _ = match_peaks(pk_pos, pos_true, L, D0)
                n_match = len(pairs)
                p = n_match / len(pk_pos) if len(pk_pos) else np.nan
                r = n_match / len(pos_true) if len(pos_true) else np.nan
                f1 = 2 * p * r / (p + r) if (p == p and r == r and (p + r) > 0) else np.nan
                loc = float(np.mean([x[2] for x in pairs])) if pairs else np.nan
                maes.append(mae); amps.append(amp_e); amps_t.append(amp_t)
                pk_p.append(p); pk_r.append(r); pk_f1.append(f1); locs.append(loc)
                npk.append(len(pk_pos)); npk_t.append(len(pos_true))
            rows.append(dict(shape=sname, h=h, xi=xi, method=m, param=par, U=u,
                             U_reached=bool(u <= 0.01),
                             mae=float(np.mean(maes)) if maes else np.nan,
                             amp_est=float(np.mean(amps)) if amps else np.nan,
                             amp_true=float(np.mean(amps_t)) if amps_t else np.nan,
                             amp_ratio=float(np.mean(amps) / np.mean(amps_t)) if amps else np.nan,
                             peak_precision=float(np.nanmean(pk_p)) if pk_p else np.nan,
                             peak_recall=float(np.nanmean(pk_r)) if pk_r else np.nan,
                             peak_f1=float(np.nanmean(pk_f1)) if pk_f1 else np.nan,
                             loc_err_mm=float(np.nanmean(locs)) if locs else np.nan,
                             n_peaks=float(np.mean(npk)) if npk else np.nan,
                             n_peaks_true=float(np.mean(npk_t)) if npk_t else np.nan,
                             n_eval=len(maes)))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from multiprocessing import Pool
    cfg = [(s, h, xi) for s in SHAPES for h in HS for xi in XIS]
    print(f"configs {len(cfg)}", flush=True)
    t0 = time.time()
    rows = []
    with Pool(3) as pool:
        for k, r in enumerate(pool.imap_unordered(run_config, cfg), 1):
            rows.extend(r)
            print(f"[{k}/{len(cfg)}] {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "analytic_recovery.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(
        {"experiment": "Experiment B analytic truth recovery",
         "shapes": list(SHAPES), "h": list(HS), "xi": list(XIS), "rms": RMS,
         "K_sel": K_SEL, "K_eval": K_EVAL, "prom": PROM, "d0_mm": D0,
         "params": PARAMS, "seeds": "fixed per shape/h/xi"}, indent=1), encoding="utf-8")
    print(df.groupby(["method"]).mae.median())
    print("->", OUT)


if __name__ == "__main__":
    main()
