"""闭合轮廓上的选尺：局部风险与闭环动态规划。

方案 F13–F14：
    R_ij = D_ij² + c_v V_ij,  u_ij = sqrt(R_ij + u0²)
    min Σ [R_i,j / r0² + γ |log(σ_j / σ_{j_prev})|],  j_0 = j_N
禁用候选代价为无穷；并列取较小带宽；全无效点切断环。
"""
from __future__ import annotations

import numpy as np


def local_risk(D: np.ndarray, V: np.ndarray, c_v: float, u0: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """D、V 为 (N, J) 的偏差与方差；返回 (R, u)。"""
    R = np.asarray(D, float) ** 2 + c_v * np.asarray(V, float)
    u = np.sqrt(np.maximum(R, 0.0) + u0**2)
    return R, u


def solve_cycle(
    risk: np.ndarray,
    sigmas_mm: np.ndarray,
    gamma: float = 0.0,
    r0: float = 0.01,
    valid: np.ndarray | None = None,
):
    """闭环动态规划选尺。

    参数
    ----
    risk : (N, J)，禁用处可设 inf 或由 valid=False 指定
    sigmas_mm : (J,)
    gamma : 带宽跳变惩罚系数
    r0 : 无量纲化尺度（mm^-1）
    valid : (N, J) bool，False 表示禁用

    返回 dict(indices, cost, fallback_mask)
    """
    risk = np.asarray(risk, float)
    N, J = risk.shape
    sig = np.asarray(sigmas_mm, float)
    log_ratio = np.abs(np.log(sig[None, :] / sig[:, None]))  # (prev, cur)
    if valid is None:
        valid = np.isfinite(risk)
    cost0 = np.where(valid, risk / r0**2, np.inf)

    if not valid.any(axis=1).all():
        # 存在全无效点：先按段求解，段外标记回退
        return _solve_segmented(cost0, log_ratio, gamma, J)

    best_cost = np.inf
    best_path = None
    for j0 in range(J):
        if not np.isfinite(cost0[0, j0]):
            continue
        dp = np.full((N, J), np.inf)
        back = np.zeros((N, J), dtype=int)
        dp[0, j0] = cost0[0, j0]
        for i in range(1, N):
            prev = dp[i - 1][:, None] + gamma * log_ratio  # (prev, cur)
            back[i] = np.argmin(prev, axis=0)
            dp[i] = prev[back[i], np.arange(J)] + cost0[i]
        total = dp[N - 1] + gamma * log_ratio[j0, :]
        jl = int(np.argmin(total))
        if np.isfinite(total[jl]) and total[jl] < best_cost:
            best_cost = float(total[jl])
            path = [jl]
            for i in range(N - 1, 0, -1):
                path.append(int(back[i, path[-1]]))
            best_path = np.array(path[::-1])
    if best_path is None:
        return {"indices": np.full(N, -1), "cost": np.inf, "fallback": np.ones(N, bool)}
    return {"indices": best_path, "cost": best_cost, "fallback": np.zeros(N, bool)}


def _solve_segmented(cost0, log_ratio, gamma, J):
    """按有效弧段分别求解；环被切断处标记回退。"""
    N = cost0.shape[0]
    ok_row = np.isfinite(cost0).any(axis=1)
    idx = np.full(N, -1)
    if not ok_row.any():
        return {"indices": idx, "cost": np.inf, "fallback": np.ones(N, bool)}
    # 旋转数组使第 0 个元素无效（保证段不跨首尾）
    start = int(np.argmin(ok_row)) if not ok_row.all() else None
    if start is None:
        sub = solve_cycle(cost0, np.arange(J, dtype=float), gamma, 1.0)
        return {"indices": sub["indices"], "cost": sub["cost"], "fallback": np.zeros(N, bool)}
    order = (np.arange(N) + start) % N
    cost_r = cost0[order]
    path_r = np.full(N, -1)
    i = 0
    while i < N:
        if not np.isfinite(cost_r[i]).any():
            i += 1
            continue
        j = i
        while j < N and np.isfinite(cost_r[j]).any():
            j += 1
        seg = cost_r[i:j]
        m = j - i
        if m == 1:
            path_r[i] = int(np.argmin(seg[0]))
        else:
            # 开链 DP（段首状态枚举）
            best, bp = np.inf, None
            for j0 in range(J):
                if not np.isfinite(seg[0, j0]):
                    continue
                dp = np.full((m, J), np.inf)
                bk = np.zeros((m, J), int)
                dp[0, j0] = seg[0, j0]
                for k in range(1, m):
                    prev = dp[k - 1][:, None] + gamma * log_ratio
                    bk[k] = np.argmin(prev, axis=0)
                    dp[k] = prev[bk[k], np.arange(J)] + seg[k]
                jl = int(np.argmin(dp[m - 1]))
                if dp[m - 1, jl] < best:
                    best = dp[m - 1, jl]
                    p = [jl]
                    for k in range(m - 1, 0, -1):
                        p.append(int(bk[k, p[-1]]))
                    bp = p[::-1]
            path_r[i:j] = bp
        i = j
    idx[order] = path_r
    return {"indices": idx, "cost": np.nan, "fallback": idx < 0}


def bias_from_difference_quotients(K: np.ndarray, t: np.ndarray, valid: np.ndarray):
    """用跨尺度差商估计局部斜率 B（方案 F12）。

    K: (N, J) 曲率；t = σ²/2；返回 (B, D) 给定 ℓ=0 时 D = t·B。
    少于三个连续有效尺度时返回 nan。
    """
    K = np.asarray(K, float)
    t = np.asarray(t, float)
    N, J = K.shape
    B = np.full(N, np.nan)
    for i in range(N):
        ok = valid[i] & np.isfinite(K[i])
        js = np.where(ok)[0]
        if len(js) < 3:
            continue
        slopes = []
        for a in range(len(js) - 1):
            for b in range(a + 1, len(js)):
                dt = t[js[b]] - t[js[a]]
                if abs(dt) > 0:
                    slopes.append((K[i, js[b]] - K[i, js[a]]) / dt)
        if slopes:
            B[i] = float(np.median(slopes))
    D = t[None, :] * B[:, None]
    return B, D
