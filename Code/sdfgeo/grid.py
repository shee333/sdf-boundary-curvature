"""物理网格与坐标约定。

约定（与 agent.md 第 4 节一致）：
- 数组索引顺序为 (row, col) = (i, j)；
- 向量物理坐标为 (x, y)，x 沿列方向（col），y 沿行方向（row）；
- 间距 h = (h_y, h_x) = (row 方向 mm, col 方向 mm)；
- 像素中心 (i, j) 的物理位置为 origin + (j*h_x, i*h_y)。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    nrow: int
    ncol: int
    spacing: tuple[float, float]  # (h_y, h_x), mm
    origin: tuple[float, float] = (0.0, 0.0)  # physical (x0, y0) of pixel (0,0)

    @property
    def hy(self) -> float:
        return float(self.spacing[0])

    @property
    def hx(self) -> float:
        return float(self.spacing[1])

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """返回物理坐标轴 (x_axis 长度 ncol, y_axis 长度 nrow)。"""
        x = self.origin[0] + np.arange(self.ncol) * self.hx
        y = self.origin[1] + np.arange(self.nrow) * self.hy
        return x, y

    def meshgrid(self) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.axes()
        return np.meshgrid(x, y)  # X, Y, both (nrow, ncol)

    def ij_to_xy(self, i, j):
        return self.origin[0] + np.asarray(j) * self.hx, self.origin[1] + np.asarray(i) * self.hy

    def xy_to_ij(self, x, y):
        return (np.asarray(y) - self.origin[1]) / self.hy, (np.asarray(x) - self.origin[0]) / self.hx

    def cell_area(self) -> float:
        return self.hx * self.hy

    def extent(self) -> tuple[float, float, float, float]:
        """物理包围盒 (xmin, xmax, ymin, ymax)。"""
        return (
            self.origin[0] - 0.5 * self.hx,
            self.origin[0] + (self.ncol - 0.5) * self.hx,
            self.origin[1] - 0.5 * self.hy,
            self.origin[1] + (self.nrow - 0.5) * self.hy,
        )

    def transposed(self) -> "Grid":
        """转置数组（row<->col）时应同步交换的网格。"""
        return Grid(self.ncol, self.nrow, (self.hx, self.hy), (self.origin[1], self.origin[0]))
