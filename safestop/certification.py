# -*- coding: utf-8 -*-
"""Stage 3：路径无偏 IPW、鞅置信界（Freedman / Plug-in EB / Betting-CS）、安全集分拣与零重跑解析器迁移。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq


@dataclass
class CertificationResult:
    """Stage 3 安全规则集与相对压缩损失认证输出。"""

    rule_names: List[str]
    ipw_means: np.ndarray            # 形状 (M,)，无偏路径 IPW 缩放均值估计
    lower_bounds: np.ndarray         # 形状 (M,)，联合置信下界 L_pi（已含 b_out 放宽）
    upper_bounds: np.ndarray         # 形状 (M,)，联合置信上界 U_pi（已含 b_out 放宽）
    inner_safe_set: List[str]        # 严格认证安全规则集 \widehat\Pi_{in}(eps)
    outer_safe_set: List[str]        # 候选外安全集 \widehat\Pi_{out}(eps)
    zones: Dict[str, str]            # 三区标签：'safe' | 'borderline' | 'excluded'
    selected_rule: str               # 推荐上线规则（优先内集 min-U，内集为空时回退外集 min-U）
    selected_from_inner: bool        # 所选规则是否来自内安全集（具有有限样本安全保证）
    compression_interval: Optional[Tuple[float, float]] = None  # [L_R, U_R]


def compute_ipw_scores(
    logged_depths: np.ndarray,
    stop_depths: np.ndarray,
    reach_probs: np.ndarray,
    scaled_scores: np.ndarray,
) -> np.ndarray:
    """
    计算路径无偏 IPW 得分矩阵 J_{i,pi} = 1{T_i >= tau_{pi,i}} / Q_{i,tau_{pi,i}} * tilde_Z_{i,tau_{pi,i}}。
    参数：
        logged_depths: (n,) 0-indexed 实际记录最大深度 T_i
        stop_depths:   (M, n) 每条规则对每个样本的停止检查点 tau_{pi,i}
        reach_probs:   (n, T) 累乘到达概率 Q_{i,t}
        scaled_scores: (n, T) 缩放至 [0, 1] 的联合得分 tilde_Z_{i,t} = (ell_{i,t} + k_t) / K
    返回：
        j_mat: (M, n) 路径 IPW 得分矩阵
    """
    t_log = np.asarray(logged_depths, dtype=int)
    tau = np.asarray(stop_depths, dtype=int)
    q_mat = np.asarray(reach_probs, dtype=float)
    z_mat = np.asarray(scaled_scores, dtype=float)
    m_rules, n = tau.shape
    sample_idx = np.broadcast_to(np.arange(n)[None, :], (m_rules, n))

    observed = (t_log[None, :] >= tau).astype(float)
    q_at_tau = q_mat[sample_idx, tau]
    if np.any((observed > 0) & (q_at_tau <= 0.0)):
        raise ValueError("存在被观测路径的到达概率 Q_{i,tau} <= 0，无法无偏加权")
    z_at_tau = z_mat[sample_idx, tau]
    safe_q = np.where(q_at_tau > 0.0, q_at_tau, 1.0)
    return (observed / safe_q) * z_at_tau


def freedman_bounds(
    j_mat: np.ndarray,
    reach_floors: np.ndarray,
    delta: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Theorem 3 闭式 Freedman--Bennett 联合置信区间。
    参数：
        j_mat:        (M, n) 路径 IPW 得分矩阵
        reach_floors: (M,) 或 (M, n) 事前锁定的确定性到达概率下界 q_{i,pi} in (0, 1]
    返回：
        (means, lower, upper)，均为形状 (M,)
    """
    j_mat = np.asarray(j_mat, dtype=float)
    m_rules, n = j_mat.shape
    q_fl = np.asarray(reach_floors, dtype=float)
    if q_fl.ndim == 1:
        q_fl = np.broadcast_to(q_fl[:, None], (m_rules, n))
    if np.any(q_fl <= 0.0) or np.any(q_fl > 1.0):
        raise ValueError("reach_floors 必须位于 (0, 1]")

    x_m = math.log(2.0 * m_rules / float(delta))
    q_min = np.min(q_fl, axis=1)
    inv_sum = np.sum(1.0 / q_fl, axis=1)
    radii = (np.sqrt(2.0 * x_m * inv_sum) + x_m / (3.0 * q_min)) / float(n)
    means = np.mean(j_mat, axis=1)
    return means, np.maximum(0.0, means - radii), np.minimum(1.0, means + radii)


def plugin_eb_bounds(
    j_mat: np.ndarray,
    reach_floors: np.ndarray,
    delta: float = 0.05,
    anytime: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    可预测代入经验伯恩斯坦鞅界（Plug-in EB，作用于归一化得分 tilde_S = q_min * J in [0, 1]）。
    当 anytime=True 时采用 i*log(i+1) 调度并取累进交集以支持随时增批。
    """
    j_mat = np.asarray(j_mat, dtype=float)
    m_rules, n = j_mat.shape
    q_fl = np.asarray(reach_floors, dtype=float)
    q_min = np.min(q_fl, axis=1) if q_fl.ndim == 2 else q_fl.copy()
    x_m = math.log(2.0 * m_rules / float(delta))

    means = np.mean(j_mat, axis=1)
    lowers = np.zeros(m_rules, dtype=float)
    uppers = np.ones(m_rules, dtype=float)

    for r in range(m_rules):
        s = np.clip(q_min[r] * j_mat[r], 0.0, 1.0)
        idx = np.arange(1, n + 1, dtype=float)
        # 严格可预测滑动均值与滑动方差（仅依赖 1..i-1）
        prefix_s = np.concatenate([[0.0], np.cumsum(s[:-1])])
        s_bar = (0.5 + prefix_s) / idx
        sq_diff = (s - s_bar) ** 2
        prefix_v = np.concatenate([[0.0], np.cumsum(sq_diff[:-1])])
        v_hat = (0.25 + prefix_v) / idx

        denom = idx * np.log(idx + 1.0) if anytime else float(n)
        rho_raw = np.sqrt(2.0 * x_m / (denom * v_hat))
        rho = np.minimum(0.75, rho_raw)
        phi_e = -np.log(1.0 - rho) - rho

        if anytime:
            c_rho = np.cumsum(rho)
            centers = np.cumsum(rho * s) / c_rho
            radii = (x_m + np.cumsum(phi_e * sq_diff)) / c_rho
            lo = float(np.max(centers - radii)) / q_min[r]
            hi = float(np.min(centers + radii)) / q_min[r]
        else:
            sum_rho = float(np.sum(rho))
            center = float(np.sum(rho * s)) / sum_rho
            radius = (x_m + float(np.sum(phi_e * sq_diff))) / sum_rho
            lo = (center - radius) / q_min[r]
            hi = (center + radius) / q_min[r]

        lowers[r] = float(np.clip(lo, 0.0, 1.0))
        uppers[r] = float(np.clip(hi, 0.0, 1.0))

    return means, lowers, uppers


def _betting_interval_1d(s: np.ndarray, alpha_rule: float, anytime: bool = False) -> Tuple[float, float]:
    """对单条规则的 [0, 1] 归一化序列 s 计算 Betting-CS 置信区间（基于 Ville 不等式）。"""
    n = len(s)
    idx = np.arange(1, n + 1, dtype=float)
    prefix_s = np.concatenate([[0.0], np.cumsum(s[:-1])])
    s_bar = (0.5 + prefix_s) / idx
    sq_diff = (s - s_bar) ** 2
    prefix_v = np.concatenate([[0.0], np.cumsum(sq_diff[:-1])])
    v_hat = (0.25 + prefix_v) / idx

    denom = idx * np.log(idx + 1.0) if anytime else float(n)
    rho_tilde = np.sqrt(2.0 * math.log(2.0 / alpha_rule) / (denom * v_hat))
    log_thresh = math.log(1.0 / alpha_rule)

    def max_log_wealth(mu0: float) -> float:
        # 计算单侧下注鞅的对数财富，返回超过阈值的裕度（< 0 表示 mu0 仍在置信集内）
        rho_p = np.minimum(0.75 / mu0, rho_tilde) if mu0 > 0.0 else rho_tilde
        rho_m = np.minimum(0.75 / (1.0 - mu0), rho_tilde) if mu0 < 1.0 else rho_tilde
        diff = s - mu0
        log_p = np.cumsum(np.log(np.maximum(1e-15, 1.0 + rho_p * diff)))
        log_m = np.cumsum(np.log(np.maximum(1e-15, 1.0 - rho_m * diff)))
        # log(0.5 * exp(log_p) + 0.5 * exp(log_m)) 数值稳定计算
        hi = np.maximum(log_p, log_m)
        log_k = hi + np.log(0.5 * (np.exp(log_p - hi) + np.exp(log_m - hi)))
        val = float(np.max(log_k)) if anytime else float(log_k[-1])
        return val - log_thresh

    center = float(np.clip(np.mean(s), 1e-6, 1.0 - 1e-6))
    # 若样本均值处已拒绝，则粗网格搜寻可行内点
    if max_log_wealth(center) >= 0.0:
        grid = np.linspace(0.0, 1.0, 201)
        vals = [max_log_wealth(float(g)) for g in grid]
        best_i = int(np.argmin(vals))
        if vals[best_i] >= 0.0:
            return 0.0, 1.0
        center = float(grid[best_i])

    # 在 [0, center] 上二分/Brent 求解下界
    if max_log_wealth(0.0) < 0.0:
        lo = 0.0
    else:
        lo = float(brentq(max_log_wealth, 0.0, center, xtol=1e-6, maxiter=60))

    # 在 [center, 1] 上二分/Brent 求解上界
    if max_log_wealth(1.0) < 0.0:
        hi = 1.0
    else:
        hi = float(brentq(max_log_wealth, center, 1.0, xtol=1e-6, maxiter=60))

    return lo, hi


def betting_cs_bounds(
    j_mat: np.ndarray,
    reach_floors: np.ndarray,
    delta: float = 0.05,
    anytime: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    方差自适应 Betting-CS 联合置信区间（Waudby-Smith & Ramdas 鞅界 + Union Bound）。
    """
    j_mat = np.asarray(j_mat, dtype=float)
    m_rules = j_mat.shape[0]
    q_fl = np.asarray(reach_floors, dtype=float)
    q_min = np.min(q_fl, axis=1) if q_fl.ndim == 2 else q_fl.copy()
    alpha_rule = float(delta) / float(m_rules)

    means = np.mean(j_mat, axis=1)
    lowers = np.zeros(m_rules, dtype=float)
    uppers = np.ones(m_rules, dtype=float)
    for r in range(m_rules):
        s = np.clip(q_min[r] * j_mat[r], 0.0, 1.0)
        lo_s, hi_s = _betting_interval_1d(s, alpha_rule=alpha_rule, anytime=anytime)
        lowers[r] = float(np.clip(lo_s / q_min[r], 0.0, 1.0))
        uppers[r] = float(np.clip(hi_s / q_min[r], 0.0, 1.0))
    return means, lowers, uppers


def certify_safe_sets(
    rule_names: Sequence[str],
    ipw_means: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    eps: float,
    b_out: float = 0.0,
    subpool_names: Optional[Sequence[str]] = None,
) -> CertificationResult:
    """
    按 Eq. (6)、Eq. (10) 与 Theorem 3 计算内外安全集、三区标签与相对压缩损失区间 [L_R, U_R]。
    """
    names = list(rule_names)
    lo = np.maximum(0.0, np.asarray(lower_bounds, dtype=float) - float(b_out))
    hi = np.minimum(1.0, np.asarray(upper_bounds, dtype=float) + float(b_out))
    min_lo = float(np.min(lo))
    min_hi = float(np.min(hi))

    in_mask = hi <= min_lo + float(eps) + 1e-12
    out_mask = lo <= min_hi + float(eps) + 1e-12

    inner_set = [names[i] for i in range(len(names)) if in_mask[i]]
    outer_set = [names[i] for i in range(len(names)) if out_mask[i]]

    zones: Dict[str, str] = {}
    for i, nm in enumerate(names):
        if in_mask[i]:
            zones[nm] = "safe"
        elif out_mask[i]:
            zones[nm] = "borderline"
        else:
            zones[nm] = "excluded"

    # 优先在内安全集中选择最小上界 min-U；内集为空时回退至外安全集 min-U
    if inner_set:
        idx_cand = [i for i in range(len(names)) if in_mask[i]]
        best_i = min(idx_cand, key=lambda i: hi[i])
        selected_from_inner = True
    else:
        idx_cand = [i for i in range(len(names)) if out_mask[i]] or list(range(len(names)))
        best_i = min(idx_cand, key=lambda i: hi[i])
        selected_from_inner = False

    comp_interval = None
    if subpool_names is not None:
        s_idx = [names.index(nm) for nm in subpool_names]
        l_r = max(0.0, float(np.min(lo[s_idx])) - min_hi)
        u_r = max(0.0, float(np.min(hi[s_idx])) - min_lo)
        comp_interval = (l_r, u_r)

    return CertificationResult(
        rule_names=names,
        ipw_means=np.asarray(ipw_means, dtype=float),
        lower_bounds=lo,
        upper_bounds=hi,
        inner_safe_set=inner_set,
        outer_safe_set=outer_set,
        zones=zones,
        selected_rule=names[best_i],
        selected_from_inner=selected_from_inner,
        compression_interval=comp_interval,
    )


def estimate_unlabeled_shift_bound(
    old_answers: np.ndarray,
    new_answers: np.ndarray,
    stop_depths: np.ndarray,
    scale_k: float,
    extra_parser_cost: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """
    计算零重跑无标注解析器迁移的规则级偏移界 b_out(pi) 与统一上界 max_pi b_out(pi)：
        b_out(pi) = (P(tilde_Y_{tau_pi} != hat_Y_{tau_pi}) + E[O_{tau_pi}]) / K
    """
    m_rules, n = stop_depths.shape
    sample_idx = np.broadcast_to(np.arange(n)[None, :], (m_rules, n))
    a_old = old_answers[sample_idx, stop_depths]
    a_new = new_answers[sample_idx, stop_depths]
    mismatch = np.array(
        [[0.0 if a_old[r, i] == a_new[r, i] else 1.0 for i in range(n)] for r in range(m_rules)],
        dtype=float,
    )
    b_per_rule = (np.mean(mismatch, axis=1) + float(extra_parser_cost)) / float(scale_k)
    return b_per_rule, float(np.max(b_per_rule))
