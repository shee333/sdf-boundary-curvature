"""从二值掩膜构建有符号距离场、提取闭合轮廓与等弧长锚点。

符号约定：内部为负、外部为正。轮廓定向为“前景在左侧”，
因此外法线 n = (T_y, -T_x) 恒指向背景（外圈向外、孔洞向内）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from skimage import measure

from .grid import Grid


class MaskError(ValueError):
    """掩膜无法可靠处理时抛出，附带明确状态码。"""

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


def check_mask(mask: np.ndarray, grid: Grid) -> list[str]:
    """返回非致命问题列表；致命问题抛 MaskError。"""
    if mask.ndim != 2:
        raise MaskError("not_2d", f"mask must be 2-D, got shape {mask.shape}")
    if mask.size == 0:
        raise MaskError("empty_array", "mask array has zero size")
    if not np.isfinite(grid.hx) or not np.isfinite(grid.hy) or grid.hx <= 0 or grid.hy <= 0:
        raise MaskError("bad_spacing", f"invalid spacing {grid.spacing}")
    if mask.shape != (grid.nrow, grid.ncol):
        raise MaskError(
            "shape_mismatch", f"mask {mask.shape} vs grid {(grid.nrow, grid.ncol)}"
        )
    fg = int(mask.sum())
    if fg == 0:
        raise MaskError("empty_mask", "no foreground pixel")
    if fg == mask.size:
        raise MaskError("full_mask", "foreground fills the whole array; no boundary")
    issues = []
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        issues.append("touches_border")
    lab, nlab = ndi.label(mask)
    if nlab > 1:
        issues.append(f"multiple_components:{nlab}")
    holes = ndi.label(~mask)[1] - 1
    if holes > 0 and not (
        ~mask[0].any() or ~mask[-1].any() or ~mask[:, 0].any() or ~mask[:, -1].any()
    ):
        issues.append(f"holes:{holes}")
    elif holes > 1:
        issues.append(f"holes:{holes}")
    return issues


def signed_edt(mask: np.ndarray, grid: Grid) -> np.ndarray:
    """双 EDT 有符号距离场：F = d_out - d_in（内部为负）。

    两次变换使用相同物理间距。零水平集落在相邻内/外格点的中点，
    与 marching squares 的 0.5 等值线一致。
    """
    m = mask.astype(bool)
    d_out = ndi.distance_transform_edt(~m, sampling=(grid.hy, grid.hx))
    d_in = ndi.distance_transform_edt(m, sampling=(grid.hy, grid.hx))
    return d_out - d_in


@dataclass
class Ring:
    points: np.ndarray  # (n,2) 物理坐标，闭合、不重复终点
    normal: np.ndarray  # (n,2) 外法线（指向背景）
    is_hole: bool
    area: float  # 有向面积绝对值，mm^2
    label: int = 0

    @property
    def n(self) -> int:
        return len(self.points)

    def perimeter(self) -> float:
        p = self.points
        return float(np.sum(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)))


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _tangents(pts: np.ndarray) -> np.ndarray:
    t = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def extract_rings(mask: np.ndarray, grid: Grid, level: float = 0.5) -> list[Ring]:
    """marching squares 提取 0.5 等值线，定向前景在左，返回全部环。"""
    m = mask.astype(np.float32)
    contours = measure.find_contours(m, level=level, fully_connected="low")
    rings: list[Ring] = []
    for k, c in enumerate(contours):
        if len(c) < 8:
            continue
        # skimage 返回 (row, col) 索引坐标
        i, j = c[:, 0], c[:, 1]
        x = grid.origin[0] + j * grid.hx
        y = grid.origin[1] + i * grid.hy
        pts = np.column_stack([x, y])
        # 去掉重复的闭合终点
        if np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        # 定向：让前景位于曲线左侧（CCW 时左=内侧）
        A = _signed_area(pts)
        t = _tangents(pts)
        n_right = np.column_stack([t[:, 1], -t[:, 0]])
        idx = np.linspace(0, len(pts) - 1, min(16, len(pts))).astype(int)
        probe = 0.4 * min(grid.hx, grid.hy)
        fg_right = _sample_mask(mask, grid, pts[idx] + n_right[idx] * probe)
        fg_left = _sample_mask(mask, grid, pts[idx] - n_right[idx] * probe)
        if fg_right.mean() > fg_left.mean():
            pts = pts[::-1]
            A = -A
        n_out = np.column_stack([_tangents(pts)[:, 1], -_tangents(pts)[:, 0]])
        # 是否孔洞：环所包围的栅格区域是否以背景为主
        is_hole = _enclosed_is_background(mask, grid, pts)
        normal = n_out  # 指向背景，对孔洞即指向洞内
        rings.append(
            Ring(
                points=pts,
                normal=normal,
                is_hole=is_hole,
                area=abs(A),
                label=k,
            )
        )
    if not rings:
        raise MaskError("no_contour", "marching squares found no closed contour")
    return rings


def _enclosed_is_background(mask, grid, pts) -> bool:
    """把环填成栅格区域，判断其内部是否以背景为主（→ 孔洞）。"""
    from skimage.draw import polygon

    j = (pts[:, 0] - grid.origin[0]) / grid.hx
    i = (pts[:, 1] - grid.origin[1]) / grid.hy
    rr, cc = polygon(i, j, shape=mask.shape)
    if rr.size == 0:
        return False
    vals = mask[rr, cc]
    if vals.size == 0:
        return False
    return float(vals.mean()) < 0.2


def _sample_mask(mask, grid, pts, default=False):
    pts = np.atleast_2d(np.asarray(pts, float))
    j = (pts[:, 0] - grid.origin[0]) / grid.hx
    i = (pts[:, 1] - grid.origin[1]) / grid.hy
    ii = np.clip(np.round(i).astype(int), 0, grid.nrow - 1)
    jj = np.clip(np.round(j).astype(int), 0, grid.ncol - 1)
    ok = (i >= 0) & (i < grid.nrow) & (j >= 0) & (j < grid.ncol)
    out = np.full(len(pts), default, dtype=bool)
    out[ok] = mask[ii[ok], jj[ok]].astype(bool)
    return out


def main_ring(rings: list[Ring]) -> Ring:
    """取包围面积最大的非孔洞外圈作为左室腔主轮廓。"""
    outer = [r for r in rings if not r.is_hole]
    if not outer:
        outer = rings
    return max(outer, key=lambda r: r.area)


def anchors(ring: Ring, ds: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按等弧长抽取锚点，返回 (points, normals, s_mm)。

    弧长从环的首点起算; 网格相位会同时平移点与 s，
    因此不同栅格化之间需要额外对齐策略（见 correspondence）。
    """
    p = ring.points
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])[:-1]
    L = seg.sum()
    n = max(8, int(round(L / ds)))
    tgt = np.arange(n) * (L / n)
    closed = np.vstack([p, p[:1]])
    sx = np.concatenate([[0.0], np.cumsum(seg)])
    q = np.column_stack(
        [np.interp(tgt, sx, closed[:, 0]), np.interp(tgt, sx, closed[:, 1])]
    )
    # 法线插值后重新归一
    tt = _tangents(q)
    nn = np.column_stack([tt[:, 1], -tt[:, 0]])
    return q, nn, tgt


@dataclass
class ContourCollection:
    rings: list[Ring]
    main: Ring
    issues: list[str] = field(default_factory=list)
