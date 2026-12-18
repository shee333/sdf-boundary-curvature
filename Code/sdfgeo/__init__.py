"""sdfgeo —— 医学影像边界几何特征的可靠测量。

物理单位 mm；内部为负、外部为正；凸外圈曲率取正。
"""
from .grid import Grid
from . import shapes, sdf, geometry, evaluate, calibration, select

__all__ = ["Grid", "shapes", "sdf", "geometry", "evaluate", "calibration", "select"]
__version__ = "0.1.0"
