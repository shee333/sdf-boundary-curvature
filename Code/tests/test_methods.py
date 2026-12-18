"""数值验收：M0–M5 曲率估计器（查新决策用基线）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdfgeo import Grid, methods, shapes, sdf  # noqa: E402


@pytest.fixture(scope="module")
def circle_case():
    g = Grid(160, 160, (1.0, 1.0), origin=(0.0, 0.0))
    c = shapes.Circle(20.0, center=(40.0, 40.0))
    mask = c.rasterize(g)
    return mask, g


def test_all_methods_sign_and_scale(circle_case):
    """凸圆的曲率应接近 1/20：所有方法符号正确、量级正确。"""
    mask, g = circle_case
    for meth, par in [("M1", 3.0), ("M2", 6.0), ("M3", 3.0), ("M4", 4.0), ("M5", 4.0)]:
        r = methods.estimate_mask(mask, g, meth, par)
        k = r["kappa"][r["valid"]]
        assert r["valid"].mean() > 0.9, meth
        assert 0.5 * (1 / 20.0) < np.median(k) < 1.5 * (1 / 20.0), (meth, np.median(k))


def test_m0_matches_raw_derivative(circle_case):
    mask, g = circle_case
    r0 = methods.estimate_mask(mask, g, "M0", 0.0)
    assert r0["valid"].mean() < 0.9  # 差分法部分投影失败
    assert np.nanmedian(np.abs(r0["kappa"])) > 0.0


def test_m1_identical_to_pipeline(circle_case):
    """methods.M1 与既有 geometry 管线逐点一致。"""
    mask, g = circle_case
    ring = sdf.main_ring(sdf.extract_rings(mask, g))
    pts, nrm, _ = sdf.anchors(ring, 0.5)
    from sdfgeo import geometry

    F = sdf.signed_edt(mask, g)
    ref = geometry.estimate_curve(F, g, pts, nrm, 1.5)
    r = methods.estimate_mask(mask, g, "M1", 1.5)
    np.testing.assert_allclose(r["kappa"], ref["kappa"], equal_nan=True)
