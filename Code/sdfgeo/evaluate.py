"""点对应、误差汇总与分割指标。

评价规则（方案第 11 节）：
- 由参考锚点沿参考法线映射到观测轮廓，按观测弧长插值预测；
- 只保留一对一、单调、偏移在窗口内的配对；
- 失败点保留在全分母中，并给出 reason。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .grid import Grid


# ---------------------------------------------------------------- geometry
def arclength(points: np.ndarray, closed: bool = True):
    p = np.asarray(points, float)
    if closed:
        d = np.roll(p, -1, axis=0) - p
    else:
        d = np.diff(p, axis=0)
    seg = np.linalg.norm(d, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if closed:
        s = s[:-1]
    return s, float(seg.sum())


def densify(points: np.ndarray, ds: float = 0.05) -> np.ndarray:
    p = np.asarray(points, float)
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    n = max(len(p), int(L / ds))
    tgt = np.linspace(0, L, n, endpoint=False)
    closed = np.vstack([p, p[:1]])
    return np.column_stack(
        [np.interp(tgt, s, closed[:, 0]), np.interp(tgt, s, closed[:, 1])]
    )


@dataclass
class PolylineLookup:
    dense: np.ndarray
    tree: cKDTree
    ds_eff: float

    @classmethod
    def build(cls, points: np.ndarray, ds: float = 0.05):
        p = np.asarray(points, float)
        seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        L = float(seg.sum())
        n = max(len(p), int(np.ceil(L / ds)))
        d = densify(p, L / n)
        return cls(d, cKDTree(np.vstack([d, d[:1]])), L / len(d))

    def nearest(self, queries: np.ndarray):
        """返回 (最近距离, 稠密索引, 该处的近似弧长)。"""
        dist, idx = self.tree.query(np.atleast_2d(queries))
        idx = np.minimum(idx, len(self.dense) - 1)
        return dist, idx, idx * self.ds_eff


# ---------------------------------------------------------------- mapping
@dataclass
class MappingConfig:
    max_offset_mm: float = 2.0
    require_monotone: bool = True


def map_to_estimate(
    ref_points: np.ndarray,
    est_points: np.ndarray,
    est_s: np.ndarray,
    est_values: dict[str, np.ndarray],
    est_valid: np.ndarray,
    cfg: MappingConfig = MappingConfig(),
):
    """把参考锚点映射到观测轮廓，按观测弧长插值预测值。

    est_* 以观测轮廓的等弧长锚点给出；返回配对结果与审计信息。
    """
    lookup = PolylineLookup.build(est_points)
    dist, idx, s_proj = lookup.nearest(ref_points)
    audit = {
        "n_ref": len(ref_points),
        "offset_mean": float(np.mean(dist)),
        "offset_max": float(np.max(dist)),
    }
    ok = dist <= cfg.max_offset_mm
    # 观测轮廓上的有效性：取最近锚点的有效状态
    j_anchor = np.clip(np.searchsorted(est_s, s_proj), 0, len(est_s) - 1)
    ok &= est_valid[j_anchor]
    if cfg.require_monotone and ok.sum() > 3:
        s_ok = s_proj[ok]
        dif = np.diff(s_ok)
        med = np.median(np.abs(dif)) + 1e-9
        bad = int(np.sum(dif < -0.5 * med))
        if bad:
            audit["monotone_breaks"] = bad
    out = {}
    for k, v in est_values.items():
        v = np.asarray(v, float).copy()
        v[~est_valid] = np.nan
        out[k] = np.interp(s_proj, est_s, v, left=np.nan, right=np.nan)
    out["offset_mm"] = dist
    out["valid"] = ok
    return out, audit


def paired_errors(
    kappa_pred: np.ndarray,
    kappa_ref: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray | None = None,
):
    """共同有效点上的误差统计。"""
    v = valid & np.isfinite(kappa_pred) & np.isfinite(kappa_ref)
    n_all = int(np.size(valid))
    n_ok = int(v.sum())
    if n_ok == 0:
        return {
            "n_total": n_all,
            "n_valid": 0,
            "valid_frac": 0.0,
            "mae": np.nan,
            "rmse": np.nan,
            "bias": np.nan,
            "max_abs": np.nan,
        }
    e = kappa_pred[v] - kappa_ref[v]
    w = None if weights is None else np.asarray(weights)[v]
    if w is not None and w.sum() > 0:
        mae = float(np.sum(w * np.abs(e)) / np.sum(w))
        rmse = float(np.sqrt(np.sum(w * e**2) / np.sum(w)))
        bias = float(np.sum(w * e) / np.sum(w))
    else:
        mae = float(np.mean(np.abs(e)))
        rmse = float(np.sqrt(np.mean(e**2)))
        bias = float(np.mean(e))
    return {
        "n_total": n_all,
        "n_valid": n_ok,
        "valid_frac": n_ok / n_all,
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "max_abs": float(np.max(np.abs(e))),
    }


# ---------------------------------------------------------------- peaks
def find_peaks_1d(kappa: np.ndarray, s: np.ndarray, min_height: float = 0.01, min_sep_mm: float = 5.0):
    """闭合轮廓上的显著局部极值（波峰与波谷）。

    用周期填充后的 prominence 检测：突出度 ≥ min_height，间距 ≥ min_sep_mm。
    """
    from scipy.signal import find_peaks

    k = np.asarray(kappa, float)
    n = len(k)
    if n < 5 or not np.isfinite(k).all():
        k = np.where(np.isfinite(k), k, 0.0)
    ds = float(np.median(np.diff(s))) if n > 2 else 1.0
    dist = max(1, int(round(min_sep_mm / max(ds, 1e-9))))
    ext = np.concatenate([k, k, k])
    out = []
    for sign in (1.0, -1.0):
        idx, _ = find_peaks(sign * ext, prominence=min_height, distance=dist)
        idx = idx[(idx >= n) & (idx < 2 * n)] - n
        out.extend(idx.tolist())
    return np.array(sorted(set(out)), dtype=int)


def peak_match(
    s_ref: np.ndarray,
    k_ref: np.ndarray,
    s_est: np.ndarray,
    k_est: np.ndarray,
    tol_mm: float = 3.0,
    min_height: float = 0.01,
    min_sep_mm: float = 5.0,
):
    """一对一峰值匹配：参考极值在 ±tol 内按符号匹配观测极值，漏检计入分母。"""
    L = float(s_ref[-1] + np.median(np.diff(s_ref)))
    ip = find_peaks_1d(k_ref, s_ref, min_height, min_sep_mm)
    iq = find_peaks_1d(k_est, s_est, min_height, min_sep_mm)
    used = set()
    rows = []
    for i in ip:
        best, bestd = None, np.inf
        for j in iq:
            if j in used or np.sign(k_est[j]) != np.sign(k_ref[i]):
                continue
            d = abs(s_est[j] - s_ref[i])
            d = min(d, L - d)
            if d < bestd:
                best, bestd = j, d
        if best is not None and bestd <= tol_mm:
            used.add(best)
            rows.append(
                {
                    "s_ref": s_ref[i],
                    "kappa_ref": k_ref[i],
                    "s_est": s_est[best],
                    "kappa_est": k_est[best],
                    "pos_err": bestd,
                    "kap_err": k_est[best] - k_ref[i],
                }
            )
        else:
            rows.append(
                {
                    "s_ref": s_ref[i],
                    "kappa_ref": k_ref[i],
                    "s_est": np.nan,
                    "kappa_est": np.nan,
                    "pos_err": np.nan,
                    "kap_err": np.nan,
                }
            )
    n_ref = len(ip)
    n_hit = sum(1 for r in rows if np.isfinite(r["s_est"]))
    kap_err = np.array([abs(r["kap_err"]) for r in rows if np.isfinite(r["kap_err"])])
    return {
        "n_ref_peaks": int(n_ref),
        "n_matched": int(n_hit),
        "match_rate": (n_hit / n_ref) if n_ref else np.nan,
        "peak_mae": float(kap_err.mean()) if len(kap_err) else np.nan,
        "peaks": rows,
    }


# ---------------------------------------------------------------- masks
def _surface(mask: np.ndarray) -> np.ndarray:
    er = ndi.binary_erosion(mask, structure=np.ones((3, 3)))
    return mask & ~er


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    inter = np.sum(a & b)
    s = a.sum() + b.sum()
    return float(2.0 * inter / s) if s else 1.0


def surface_distances(a: np.ndarray, b: np.ndarray, grid: Grid):
    sa, sb = _surface(a.astype(bool)), _surface(b.astype(bool))
    da = ndi.distance_transform_edt(~sa, sampling=(grid.hy, grid.hx))
    db = ndi.distance_transform_edt(~sb, sampling=(grid.hy, grid.hx))
    d_ab = da[sb]
    d_ba = db[sa]
    return d_ab, d_ba


def hd95(a, b, grid: Grid) -> float:
    d_ab, d_ba = surface_distances(a, b, grid)
    allv = np.concatenate([d_ab, d_ba])
    return float(np.percentile(allv, 95))


def assd(a, b, grid: Grid) -> float:
    d_ab, d_ba = surface_distances(a, b, grid)
    return float(0.5 * (d_ab.mean() + d_ba.mean()))


def curve_distances(p: np.ndarray, q: np.ndarray):
    """两条闭合曲线的双向最近点距离（稠密采样）。"""
    pd, qd = densify(p, 0.05), densify(q, 0.05)
    tq, tp = cKDTree(np.vstack([qd, qd[:1]])), cKDTree(np.vstack([pd, pd[:1]]))
    d1, _ = tq.query(pd)
    d2, _ = tp.query(qd)
    return d1, d2


def curve_hd95(p, q) -> float:
    d1, d2 = curve_distances(p, q)
    return float(np.percentile(np.concatenate([d1, d2]), 95))
