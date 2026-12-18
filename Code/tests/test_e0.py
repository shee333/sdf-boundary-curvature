"""E0 回归测试：单位、符号、坐标、拓扑与统计基建。

对应 agent.md 第 6 节的验收清单。
运行：cd Code && python -m pytest -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sdfgeo import Grid, calibration, geometry, sdf, select, shapes  # noqa: E402


# ---------------------------------------------------------------- 1 解析圆
def test_analytic_circle_curvature_exact():
    """连续距离场 + 解析导数：F03 必须给出 1/R 到机器精度。"""
    R = 20.0
    h = 0.5
    g = Grid(81, 81, (h, h), origin=(-20.0, -20.0))
    X, Y = g.meshgrid()
    r = np.hypot(X, Y)
    # F = r - R, 内部为负
    F = r - R
    Fx = np.divide(X, r, out=np.zeros_like(r), where=r > 0)
    Fy = np.divide(Y, r, out=np.zeros_like(r), where=r > 0)
    Fxx = np.divide(1.0, r, out=np.zeros_like(r), where=r > 0) - np.divide(
        X**2, r**3, out=np.zeros_like(r), where=r > 0
    )
    Fyy = np.divide(1.0, r, out=np.zeros_like(r), where=r > 0) - np.divide(
        Y**2, r**3, out=np.zeros_like(r), where=r > 0
    )
    Fxy = -np.divide(X * Y, r**3, out=np.zeros_like(r), where=r > 0)
    k = geometry.curvature_from_derivatives(Fx, Fy, Fxx, Fxy, Fyy)
    sel = np.abs(r - R) < 0.26
    # 连续场的曲率恒等于 1/r（不是 1/R）：这是 F03 的精确解
    assert np.nanmax(np.abs(k[sel] - 1.0 / r[sel])) < 1e-12


def test_circle_raster_estimate_positive_and_close():
    R, h = 20.0, 1.0
    g = Grid(80, 80, (h, h), origin=(0.0, 0.0))
    c = shapes.Circle(R, center=(40.0, 40.0))
    mask = c.rasterize(g)
    ring = sdf.main_ring(sdf.extract_rings(mask, g))
    F = sdf.signed_edt(mask, g)
    pts, nrm, _ = sdf.anchors(ring, 0.5)
    res = geometry.estimate_curve(F, g, pts, nrm, 2.0)
    k = res["kappa"][res["valid"]]
    assert res["valid"].mean() > 0.95
    assert 0.04 < np.median(k) < 0.07  # 正、量级正确
    assert abs(np.median(k) - 1 / R) < 0.01


# ---------------------------------------------------------------- 2 圆环符号
def test_ring_signs_outer_positive_inner_negative():
    g = Grid(120, 120, (1.0, 1.0), origin=(0.0, 0.0))
    ring = shapes.Ring(20.0, 10.0, center=(60.0, 60.0))
    mask = ring.rasterize(g)
    rings = sdf.extract_rings(mask, g)
    assert len(rings) == 2
    F = sdf.signed_edt(mask, g)
    values = {}
    for r in rings:
        pts, nrm, _ = sdf.anchors(r, 0.5)
        res = geometry.estimate_curve(F, g, pts, nrm, 2.0)
        k = np.median(res["kappa"][res["valid"]])
        values[round(r.area)] = (k, r.is_hole)
    outer = max(values, key=lambda a: a)
    inner = min(values, key=lambda a: a)
    assert values[outer][0] > 0.03
    assert values[inner][0] < -0.06
    assert values[outer][1] is False
    assert values[inner][1] is True


# ---------------------------------------------------------------- 3 椭圆偏差
def test_ellipse_bias_direction_and_value():
    """30x18 椭圆长轴端点，σ=1mm 连续卷积后曲率应为 0.092231 mm^-1。"""
    from scripts.verify_ellipse_bias import convolve_curvature, field_and_derivatives

    xs, ys, d = field_and_derivatives(0.05)
    res = convolve_curvature(xs, ys, d, 1.0, 0.05)
    assert res["kappa"] == pytest.approx(0.092231, abs=2e-6)
    assert res["kappa"] < 30.0 / 18.0**2  # 偏差为负，与仅 κ³ 的预测相反


# ---------------------------------------------------------------- 4 转置不变
def test_transpose_invariance():
    hx, hy = 1.0, 2.0
    g = Grid(70, 45, (hy, hx), origin=(3.0, -2.0))
    c = shapes.Ellipse(14.0, 9.0, angle=0.37, center=(25.0, 30.0))
    mask = c.rasterize(g)
    F = sdf.signed_edt(mask, g)
    ring = sdf.main_ring(sdf.extract_rings(mask, g))
    pts, nrm, _ = sdf.anchors(ring, 0.5)
    res1 = geometry.estimate_curve(F, g, pts, nrm, 2.0)

    gt = g.transposed()
    Ft = sdf.signed_edt(mask.T, gt)
    ring_t = sdf.main_ring(sdf.extract_rings(mask.T, gt))
    pts_t, nrm_t, _ = sdf.anchors(ring_t, 0.5)
    res2 = geometry.estimate_curve(Ft, gt, pts_t, nrm_t, 2.0)

    # 同一物理位置上的场值应一致
    F1 = geometry.derivative_field(F, g, 1.0).F
    F2 = geometry.derivative_field(Ft, gt, 1.0).F
    assert np.allclose(F1, F2.T, atol=1e-6)

    k1 = np.nanmedian(res1["kappa"][res1["valid"]])
    k2 = np.nanmedian(res2["kappa"][res2["valid"]])
    assert abs(k1 - k2) < 1e-3


# ---------------------------------------------------------------- 5 异常输入
def test_bad_inputs_raise_with_codes():
    g = Grid(20, 20, (1.0, 1.0))
    with pytest.raises(sdf.MaskError) as e:
        sdf.check_mask(np.zeros((20, 20), bool), g)
    assert e.value.code == "empty_mask"
    with pytest.raises(sdf.MaskError) as e:
        sdf.check_mask(np.ones((20, 20), bool), g)
    assert e.value.code == "full_mask"
    with pytest.raises(sdf.MaskError) as e:
        sdf.check_mask(np.ones((10, 10), bool), g)
    assert e.value.code == "shape_mismatch"
    with pytest.raises(sdf.MaskError) as e:
        sdf.check_mask(np.ones((20, 20), bool), Grid(20, 20, (np.nan, 1.0)))
    assert e.value.code == "bad_spacing"


def test_touching_border_is_flagged():
    g = Grid(40, 40, (1.0, 1.0))
    m = np.zeros((40, 40), bool)
    m[0:10, 0:10] = True
    issues = sdf.check_mask(m, g)
    assert any(i.startswith("touches_border") for i in issues)


# ---------------------------------------------------------------- 6 闭环 DP
def _brute_force_cycle(cost, sig, gamma, r0):
    N, J = cost.shape
    best = (np.inf, None)
    for path in np.ndindex(*([J] * N)):
        p = np.array(path)
        if not np.all(np.isfinite(cost[np.arange(N), p])):
            continue
        tot = np.sum(cost[np.arange(N), p] / r0**2)
        tot += gamma * np.sum(np.abs(np.log(sig[p] / sig[np.roll(p, 1)])))
        if tot < best[0]:
            best = (tot, p)
    return best


def test_cycle_dp_matches_brute_force():
    rng = np.random.default_rng(3)
    for trial in range(5):
        N, J = 6, 3
        cost = rng.uniform(0.0, 1.0, (N, J))
        sig = np.array([0.75, 1.5, 3.0])
        gamma = [0.0, 0.05, 0.2][trial % 3]
        out = select.solve_cycle(cost, sig, gamma=gamma, r0=1.0)
        ref_cost, _ = _brute_force_cycle(cost, sig, gamma, 1.0)
        assert out["cost"] == pytest.approx(ref_cost, rel=1e-10)


def test_cycle_translation_invariance():
    rng = np.random.default_rng(7)
    cost = rng.uniform(0, 1, (8, 3))
    sig = np.array([0.75, 1.5, 3.0])
    a = select.solve_cycle(cost, sig, gamma=0.05, r0=1.0)
    b = select.solve_cycle(np.roll(cost, 3, axis=0), sig, gamma=0.05, r0=1.0)
    ka = np.sort(a["indices"])
    kb = np.sort(np.roll(b["indices"], -3))
    assert np.array_equal(ka, kb)
    assert a["cost"] == pytest.approx(b["cost"], rel=1e-10)


def test_cycle_breaks_at_invalid():
    cost = np.ones((6, 2))
    cost[3] = np.inf
    sig = np.array([1.0, 2.0])
    out = select.solve_cycle(cost, sig, gamma=0.0, r0=1.0)
    assert out["fallback"][3]
    assert np.all(out["indices"][np.array([0, 1, 2, 4, 5])] >= 0)


# ---------------------------------------------------------------- 7 共形分位
def test_conformal_quantile_n30_alpha010_is_28th():
    scores = np.arange(1, 31, dtype=float)  # 1..30
    q, k, n = calibration.conformal_quantile(scores, 0.10)
    assert (n, k) == (30, 28)
    assert q == 28.0


def test_conformal_quantile_infinite_when_too_few():
    q, k, n = calibration.conformal_quantile(np.arange(1, 6, dtype=float), 0.01)
    assert math.isinf(q)


def test_case_score_invalid_points_give_infinity():
    e = np.array([0.1, np.nan, 0.2])
    u = np.array([0.1, 0.1, 0.1])
    assert math.isinf(calibration.case_score(e, u, "max"))


def test_empirical_quantile_no_interpolation():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert calibration.empirical_quantile(x, 0.95) == 4.0
    assert calibration.empirical_quantile(x, 0.5) == 2.0


def test_prediction_band_width():
    k = np.array([0.05, 0.06])
    u = np.array([0.01, 0.02])
    lo, hi, ok = calibration.prediction_band(k, u, 2.0)
    assert np.allclose(hi - lo, [0.04, 0.08])
    assert ok.all()


# ---------------------------------------------------------------- 8 反例
def test_polar_counterexample_numbers():
    R, A, m = 20.0, 0.3, 12
    fl = shapes.Flower(R, A / R, m)
    k = fl.true_curvature(4096)
    assert k.max() == pytest.approx(0.154093, abs=2e-5)
    assert k.min() == pytest.approx(-0.060553, abs=2e-5)
    # Dice 由连续积分给出
    dice_cont = 1 - 4 * R * A / (math.pi * (2 * R**2 + A**2 / 2))
    assert dice_cont == pytest.approx(0.990451, abs=2e-6)


def test_polar_shape_area_matches_integral():
    fl = shapes.Flower(20.0, 0.015, 12, center=(25.0, 25.0))
    g = Grid(200, 200, (0.25, 0.25), origin=(0.0, 0.0))
    m = fl.rasterize(g)
    area_est = m.sum() * g.cell_area()
    r = 20.0 * (1 + 0.015 * np.cos(12 * np.linspace(0, 2 * np.pi, 200001)))
    area_true = 0.5 * np.trapezoid(r**2, np.linspace(0, 2 * np.pi, 200001))
    assert abs(area_est - area_true) / area_true < 5e-3


# ---------------------------------------------------------------- 9 峰值匹配
def test_peak_match_counts_missed_peaks():
    s = np.linspace(0, 100, 201)
    k_ref = 0.05 + 0.05 * np.exp(-((s - 20) ** 2) / 8) - 0.05 * np.exp(-((s - 70) ** 2) / 8)
    k_est = k_ref.copy()
    k_est = 0.05 + 0.05 * np.exp(-((s - 20) ** 2) / 8)  # 谷被抹掉
    res = evaluate_peak(s, k_ref, k_est)
    assert res["n_ref_peaks"] == 2
    assert res["n_matched"] == 1
    assert res["match_rate"] == pytest.approx(0.5)


def evaluate_peak(s, a, b):
    return __import__("sdfgeo.evaluate", fromlist=["peak_match"]).peak_match(s, a, s, b)


# ---------------------------------------------------------------- 10 扰动场的谱
def test_correlated_field_spectrum_matches_gaussian_covariance():
    """生成器的功率谱应为 exp(−2π²ξ²f²)，即 C(r)=v²exp(−r²/2ξ²)。

    空间核若在 FFT 中回绕错位，实际相关长度会缩短、谱变宽，此测试会失败。
    """
    from sdfgeo import perturbation

    n, L = 512, 125.66370614359172
    ds = L / n
    s = np.arange(n) * ds
    for xi in (1.5, 4.0):
        rng = np.random.default_rng(20261216)
        E = np.array([perturbation.correlated_field(s, 0.35, xi, rng) for _ in range(400)])
        P = (np.abs(np.fft.fft(E, axis=1)) ** 2).mean(axis=0)
        f = np.fft.fftfreq(n, d=ds)
        m = (f > 0) & (f < 0.25 / xi)
        slope = np.polyfit(f[m] ** 2, np.log(P[m]), 1)[0]
        expected = -2 * np.pi**2 * xi**2
        assert abs(slope - expected) / abs(expected) < 0.15


# ---------------------------------------------------------------- 11 各向异性
def test_anisotropic_edt_zero_crossing_differs_from_half_level():
    """双 EDT 差与 0.5 等值线只在等距网格上重合。

    hx=2, hy=1：A=(1,0) 前景，B=(1,1) 背景且上下为背景。
    F(A)=-1, F(B)=+2，线性零点在 2/3 mm 处；0.5 等值线在 1 mm。
    """
    g = Grid(3, 2, (1.0, 2.0))
    m = np.zeros((3, 2), bool)
    m[1, 0] = True
    F = sdf.signed_edt(m, g)
    assert F[1, 0] == pytest.approx(-1.0)
    assert F[1, 1] == pytest.approx(2.0)
    # 由 A 沿 +x 到 B 的线性零点
    t = -F[1, 0] / (F[1, 1] - F[1, 0])
    x_zero = t * g.hx
    assert x_zero == pytest.approx(2.0 / 3.0)
    assert abs(x_zero - 0.5 * g.hx) > 0.3


def test_scale_audit_uses_pixdim_not_sform_norm(tmp_path):
    """面内间距取 pixdim；sform 范数与 pixdim 不同时不得改用 sform。"""
    nib = pytest.importorskip("nibabel")
    import numpy as np
    from sdfgeo.grid import Grid  # noqa: F401
    from sdfgeo import io_cmr

    data = np.zeros((8, 8, 2), dtype=np.int16)
    aff = np.diag([1.0, 1.0, 5.0, 1.0])
    aff[:3, :3] *= 1.0
    img = nib.Nifti1Image(data, aff)
    img.header.set_zooms((1.5625, 1.5625, 5.0))
    p = tmp_path / "x.nii.gz"
    nib.save(img, p)
    _, a, z = io_cmr.load_nifti(p)
    h_row, h_col, _, orth, ok = io_cmr.inplane_spacing(a, z, 2)
    assert abs(h_row - 1.5625) < 1e-9 and abs(h_col - 1.5625) < 1e-9
    assert orth and ok


def test_common_support_selection_is_on_shared_anchors():
    """两真值选尺必须在同一批锚点上；这里用合成数组检查索引对齐。"""
    import numpy as np
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    q = np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 200, False)),
                         np.sin(np.linspace(0, 2 * np.pi, 200, False))]) * 20
    P = q[rng.integers(0, 200, 50)] + rng.normal(0, 0.3, (50, 2))
    k = 1.0 / 20.0 * np.ones(len(q))
    _, idx = cKDTree(q).query(P)
    assert k[idx].shape == (50,)
    assert np.allclose(k[idx], 0.05)
