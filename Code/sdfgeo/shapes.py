"""解析形状、稠密轮廓与法向扰动。

所有形状在物理坐标 (x, y)、单位 mm 下定义。内部为负、外部为正；
外圈按逆时针（CCW）参数化，凸外圈曲率为正。

每个形状提供：
- dense_curve(n)   : (n,2) 稠密曲线点（闭合，不重复终点）
- arc_length(n)    : 同上并返回累计弧长
- inside(X, Y)     : 向量化内外判定（True = 内部）
- kappa_at_theta / analytic curvature on the dense curve
"""
from __future__ import annotations

import numpy as np

from .grid import Grid

TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------- helpers
def resample_closed(points: np.ndarray, ds: float) -> np.ndarray:
    """把闭合折线按等弧长重采样，步长约 ds，不重复终点。"""
    p = np.asarray(points, float)
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    n = max(8, int(round(L / ds)))
    targets = np.arange(n) * (L / n)
    closed = np.vstack([p, p[:1]])
    x = np.interp(targets, s, closed[:, 0])
    y = np.interp(targets, s, closed[:, 1])
    return np.column_stack([x, y])


def arclength_and_tangent(points: np.ndarray):
    """闭合曲线的累计弧长（不含重复终点）与单位切向量（中心差分）。"""
    p = np.asarray(points, float)
    n = len(p)
    d = np.roll(p, -1, axis=0) - p
    seg = np.linalg.norm(d, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])[:-1]
    t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return s, seg.sum(), t


def outward_normals_ccw(points: np.ndarray) -> np.ndarray:
    """CCW 曲线的外法线：n = (T_y, -T_x)。"""
    _, _, t = arclength_and_tangent(points)
    return np.column_stack([t[:, 1], -t[:, 0]])


def numeric_curvature_ccw(points: np.ndarray, ds: float | None = None) -> np.ndarray:
    """由稠密闭合折线数值求有符号曲率（CCW 为正）。

    先用等弧长重采样保证均匀参数化，再用周期中心差分求一、二阶导。
    """
    p = resample_closed(points, ds) if ds is not None else np.asarray(points, float)
    n = len(p)
    ang = TWO_PI * np.arange(n) / n  # 均匀参数（弧长近似均匀）
    # 周期谱微分：对坐标做 FFT 求导，精度高于有限差分
    k = np.fft.fftfreq(n, d=1.0 / n)  # 整数频率
    d1 = np.fft.ifft(1j * k * np.fft.fft(p[:, 0])).real, np.fft.ifft(
        1j * k * np.fft.fft(p[:, 1])
    ).real
    d2 = np.fft.ifft(-(k**2) * np.fft.fft(p[:, 0])).real, np.fft.ifft(
        -(k**2) * np.fft.fft(p[:, 1])
    ).real
    x1, y1 = d1
    x2, y2 = d2
    kap = (x1 * y2 - y1 * x2) / np.power(x1**2 + y1**2, 1.5)
    del ang
    return kap


# ---------------------------------------------------------------- shapes
class Shape:
    """基类：稠密曲线 + 内外判定 + 解析曲率（若可用）。

    signed_distance_and_arclength 用于把“沿法向的位移场”精确翻译为区域：
    点 p 属于扰动后区域 ⇔ d_clean(p) < η(s_nearest(p))。
    这在法向映射一一对应的条件下与扰动曲线严格等价。
    """

    name = "shape"

    def signed_distance_and_arclength(self, X, Y):  # pragma: no cover - optional
        return None

    def dense_curve(self, n: int = 8192) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def inside(self, X, Y):  # pragma: no cover - abstract
        raise NotImplementedError

    def inside_curve(self, n: int = 40000) -> np.ndarray:
        """用于精确内外判定的稠密折线。"""
        return self.dense_curve(n)

    def rasterize(self, grid: Grid) -> np.ndarray:
        X, Y = grid.meshgrid()
        return self.inside(X, Y)

    def perimeter(self, n: int = 16384) -> float:
        p = self.dense_curve(n)
        return float(np.sum(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)))

    def true_curvature(self, n: int = 16384) -> np.ndarray:
        """默认用稠密折线数值求曲率。"""
        return numeric_curvature_ccw(self.dense_curve(n))


class Circle(Shape):
    def __init__(self, radius: float, center=(0.0, 0.0)):
        self.R = float(radius)
        self.c = np.asarray(center, float)

    name = "circle"

    def dense_curve(self, n: int = 8192):
        th = TWO_PI * np.arange(n) / n
        return np.column_stack(
            [self.c[0] + self.R * np.cos(th), self.c[1] + self.R * np.sin(th)]
        )

    def inside(self, X, Y):
        return (np.asarray(X) - self.c[0]) ** 2 + (np.asarray(Y) - self.c[1]) ** 2 <= self.R**2

    def true_curvature(self, n: int = 8192):
        return np.full(n, 1.0 / self.R)

    def signed_distance_and_arclength(self, X, Y):
        dx = np.asarray(X) - self.c[0]
        dy = np.asarray(Y) - self.c[1]
        r = np.hypot(dx, dy)
        th = np.arctan2(dy, dx) % TWO_PI
        return r - self.R, self.R * th


class Ellipse(Shape):
    """半轴 a（x 方向）、b（y 方向），可旋转 angle（弧度）。"""

    def __init__(self, a: float, b: float, angle: float = 0.0, center=(0.0, 0.0)):
        self.a = float(a)
        self.b = float(b)
        self.ang = float(angle)
        self.c = np.asarray(center, float)
        self._c, self._s = np.cos(self.ang), np.sin(self.ang)

    name = "ellipse"

    def dense_curve(self, n: int = 8192):
        t = TWO_PI * np.arange(n) / n
        x = self.a * np.cos(t)
        y = self.b * np.sin(t)
        xr = self._c * x - self._s * y + self.c[0]
        yr = self._s * x + self._c * y + self.c[1]
        return np.column_stack([xr, yr])

    def inside(self, X, Y):
        dx = np.asarray(X) - self.c[0]
        dy = np.asarray(Y) - self.c[1]
        u = self._c * dx + self._s * dy
        v = -self._s * dx + self._c * dy
        return (u / self.a) ** 2 + (v / self.b) ** 2 <= 1.0

    # 解析曲率（参数 t 为椭圆参数角，非极角）
    def curvature_at_param(self, t):
        a, b = self.a, self.b
        v2 = a**2 * np.sin(t) ** 2 + b**2 * np.cos(t) ** 2
        return a * b / v2**1.5

    def true_curvature(self, n: int = 8192):
        t = TWO_PI * np.arange(n) / n
        return self.curvature_at_param(t)

    def _arc_table(self, n: int = 8192):
        t = TWO_PI * np.arange(n + 1) / n
        return t, self._arc_at_t(t)

    def _arc_at_t(self, t):
        if getattr(self, "_arc_cache", None) is None:
            tt = np.linspace(0, TWO_PI, 8193)
            x = self.a * np.cos(tt)
            y = self.b * np.sin(tt)
            seg = np.hypot(np.diff(x), np.diff(y))
            self._arc_cache = (tt, np.concatenate([[0.0], np.cumsum(seg)]))
        tt, ss = self._arc_cache
        return np.interp(np.mod(t, TWO_PI), tt, ss)

    def signed_distance_and_arclength(self, X, Y):
        P = np.column_stack([np.ravel(X), np.ravel(Y)])
        d, t = self.nearest_distance(P)
        inside = self.inside(P[:, 0], P[:, 1])
        d = np.where(inside, -d, d)
        s = self._arc_at_t(t)
        shp = np.shape(X)
        return d.reshape(shp), s.reshape(shp)

    def nearest_distance(self, P: np.ndarray, iters: int = 40) -> np.ndarray:
        """点到椭圆（旋转前坐标系）的精确欧氏距离，Newton 求最近点参数。"""
        P = np.asarray(P, float)
        dx = P[:, 0] - self.c[0]
        dy = P[:, 1] - self.c[1]
        u = self._c * dx + self._s * dy
        v = -self._s * dx + self._c * dy
        a, b = self.a, self.b
        # 初值：同象限参数角
        t = np.arctan2(a * v, b * u)
        for _ in range(iters):
            ct, st = np.cos(t), np.sin(t)
            ex, ey = a * ct, b * st
            fx, fy = ex - u, ey - v
            # g(t) = f·E' ; g' = |E'|^2 + f·E''
            g = fx * (-a * st) + fy * (b * ct)
            gp = (a * st) ** 2 + (b * ct) ** 2 + fx * (-a * ct) + fy * (-b * st)
            gp = np.where(np.abs(gp) < 1e-12, 1e-12, gp)
            step = g / gp
            step = np.clip(step, -0.5, 0.5)
            t = t - step
        ct, st = np.cos(t), np.sin(t)
        d = np.hypot(a * ct - u, b * st - v)
        return d, t


class Ring(Shape):
    """圆环：外圆 R_out，同心灵长孔 R_in。"""

    name = "ring"

    def __init__(self, r_out: float, r_in: float, center=(0.0, 0.0)):
        self.r_out = float(r_out)
        self.r_in = float(r_in)
        self.c = np.asarray(center, float)

    def dense_curve(self, n: int = 8192):
        return Circle(self.r_out, self.c).dense_curve(n)

    def inside(self, X, Y):
        r2 = (np.asarray(X) - self.c[0]) ** 2 + (np.asarray(Y) - self.c[1]) ** 2
        return (r2 <= self.r_out**2) & (r2 >= self.r_in**2)


class PolarShape(Shape):
    """极径 r(θ) 定义的星形区域（关于 center）。

    r(theta) 需为周期函数；提供 dr, ddr 时可给出解析曲率，
    否则用稠密折线数值求曲率。
    """

    name = "polar"

    def __init__(self, rfun, center=(0.0, 0.0), drfun=None, ddrfun=None):
        self.rfun = rfun
        self.drfun = drfun
        self.ddrfun = ddrfun
        self.c = np.asarray(center, float)

    def dense_curve(self, n: int = 8192):
        th = TWO_PI * np.arange(n) / n
        r = self.rfun(th)
        return np.column_stack(
            [self.c[0] + r * np.cos(th), self.c[1] + r * np.sin(th)]
        )

    def inside(self, X, Y):
        dx = np.asarray(X) - self.c[0]
        dy = np.asarray(Y) - self.c[1]
        th = np.arctan2(dy, dx)
        r = self.rfun(th)
        return dx**2 + dy**2 <= r**2

    def true_curvature(self, n: int = 8192):
        if self.drfun is None or self.ddrfun is None:
            return numeric_curvature_ccw(self.dense_curve(n))
        th = TWO_PI * np.arange(n) / n
        r, r1, r2 = self.rfun(th), self.drfun(th), self.ddrfun(th)
        return (r**2 + 2 * r1**2 - r * r2) / np.power(r**2 + r1**2, 1.5)


class Flower(PolarShape):
    """r = R (1 + a cos(m θ + ψ))，a>0 时外凸花形。"""

    name = "flower"

    def __init__(self, R: float, a: float, m: int, psi: float = 0.0, center=(0.0, 0.0)):
        self.R, self.a, self.m, self.psi = float(R), float(a), int(m), float(psi)

        def rfun(th):
            return self.R * (1.0 + self.a * np.cos(self.m * th + self.psi))

        def drfun(th):
            return -self.R * self.a * self.m * np.sin(self.m * th + self.psi)

        def ddrfun(th):
            return -self.R * self.a * self.m**2 * np.cos(self.m * th + self.psi)

        super().__init__(rfun, center, drfun, ddrfun)


class PerturbedCurve:
    """对基形状沿外法线施加 η(s) 位移后的曲线。

    参数
    ----
    base : Shape
    eta  : callable(s_mm, L_mm) -> 位移（mm，外法向为正）
    """

    def __init__(self, base: Shape, eta, n: int = 32768):
        self.base = base
        self.eta = eta
        p0 = base.dense_curve(n)
        s, L, _ = arclength_and_tangent(p0)
        self._clean = p0
        self._s = s
        self._L = L
        nrm = outward_normals_ccw(p0)
        self._disp = np.asarray(eta(s, L), float)
        self.curve = p0 + nrm * self._disp[:, None]
        self.kappa = numeric_curvature_ccw(self.curve)

    @property
    def L(self) -> float:
        return self._L

    @property
    def rms_displacement(self) -> float:
        return float(np.sqrt(np.mean(self._disp**2)))

    @property
    def max_displacement(self) -> float:
        return float(np.max(np.abs(self._disp)))

    def dense_curve(self, n: int | None = None):
        return self.curve if n is None else resample_closed(self.curve, self._L / n)

    def true_curvature(self, n: int | None = None):
        return self.kappa if n is None else numeric_curvature_ccw(self.dense_curve(n))

    def inside(self, X, Y):
        d = s = None
        if hasattr(self.base, "signed_distance_and_arclength"):
            out = self.base.signed_distance_and_arclength(X, Y)
            if out is not None:
                d, s = out
        if d is None:
            P = np.column_stack([np.ravel(X), np.ravel(Y)])
            return points_in_polygon(P, self.curve).reshape(np.shape(X))
        # 精确：p 在扰动区域内 ⇔ d_clean(p) < η(s_nearest(p))
        return d < self.eta(s, self._L)

    def rasterize(self, grid: Grid):
        X, Y = grid.meshgrid()
        return self.inside(X, Y)


def points_in_polygon(P: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """射线法内外判定；poly 为闭合折线（不重复终点）。"""
    P = np.asarray(P, float)
    x, y = P[:, 0], P[:, 1]
    n = len(poly)
    xj, yj = poly[:, 0], poly[:, 1]
    xi, yi = np.roll(xj, 1), np.roll(yj, 1)
    inside = np.zeros(len(P), dtype=bool)
    for k in range(n):
        x1, y1, x2, y2 = xi[k], yi[k], xj[k], yj[k]
        cond = ((y1 > y) != (y2 > y)) & (
            x < (x2 - x1) * (y - y1) / np.where(y2 == y1, 1e-30, (y2 - y1)) + x1
        )
        inside ^= cond
    return inside


def sinusoid_eta(A: float, wavelength: float, L: float | None = None, phase: float = 0.0):
    """η(s) = A cos(2π s/λ + phase)。λ 取 mm；当给定 L 时取整数圈数。"""

    def eta(s, Lmm):
        lam = wavelength
        return A * np.cos(TWO_PI * s / lam + phase)

    return eta


def integer_cycle_eta(A: float, m: int, phase: float = 0.0):
    """η(s) = A cos(2π m s / L + phase)，保证沿整圈连续。"""

    def eta(s, L):
        return A * np.cos(TWO_PI * m * s / L + phase)

    return eta
