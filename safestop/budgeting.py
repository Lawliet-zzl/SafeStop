# -*- coding: utf-8 -*-
"""Stage 2：嵌套深度采样最优阶梯调度、预算饱和点与前缀恢复随机续采。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np


@dataclass
class NestedBudgetPlan:
    """嵌套深度采样的最优阶梯保持率与预算分析结果。"""

    keep_rates: np.ndarray          # 长度 T，rho_1^* = 1 >= rho_2^* >= ... >= rho_T^* > 0
    step_continue_probs: np.ndarray # 长度 T-1，每步条件续采概率 rho_{t+1}^* / rho_t^*
    expected_extra_tokens: float    # 期望总额外校准 token 消耗 n * sum_{t>=2} a_t * rho_t^*
    full_extra_tokens: float        # 全深度续采额外 token 消耗 n * sum_{t>=2} a_t
    token_saving_ratio: float       # 相对全续采的 token 节省比例（0~1）
    expected_depth: float           # 单条样本期望到达深度 sum_{t=1}^T rho_t^*


@dataclass
class BudgetFrontierResult:
    """预算-精度前沿与预算饱和拐点。"""

    omega_bud: float                # Omega_bud = sum_{t=2}^T a_t * max_{j>=t} omega_j
    omega_max: float                # omega_max = max_{j>=2} omega_j
    saturation_budget: float        # 预算饱和点 B_sat = n * Omega_bud / omega_max
    budgets: np.ndarray             # 输入额外预算网格 B
    precision_frontier: np.ndarray  # 最优精度前沿 eta^*(B) = sqrt(max(Omega_bud/B, omega_max/n))


@dataclass
class RolloutLog:
    """单遍可预测随机续采日志，供 Stage 3 无偏 IPW 认证使用。"""

    logged_depths: np.ndarray       # 形状 (n,)，0-indexed 实际记录到的最大检查点 T_i in {0, ..., T-1}
    reach_probs: np.ndarray         # 形状 (n, T)，累乘到达概率 Q_{i,t}（Q_{i,0} = 1）
    step_probs: np.ndarray          # 形状 (n, T-1)，每步条件续采概率 e_{i,j}
    full_depth_floors: np.ndarray   # 形状 (n, T)，事前锁定的非增全深度下界 q_{i,t}^{full}
    extra_tokens_spent: float       # 本轮实际消耗的额外续采 token 总量


def compute_step_down_schedule(
    stage_budgets: Sequence[float],
    sample_demands: Sequence[float],
    n: int,
) -> NestedBudgetPlan:
    """
    计算嵌套深度采样的坐标最小阶梯保持率：
        rho_1^* = 1,   rho_t^* = (1 / n) * max_{j >= t} m_j   (t = 2, ..., T)
    参数：
        stage_budgets: 长度 T 的各阶段 token 预算 a_{1:T}（a_t >= 0，且 sum_{t>=2} a_t > 0）
        sample_demands: 长度 T-1 的有效样本需求 m_{2:T}，需满足 0 < m_t <= n
        n: 总校准样本数
    """
    a = np.asarray(stage_budgets, dtype=float)
    m = np.asarray(sample_demands, dtype=float)
    t_steps = len(a)
    if t_steps < 2:
        raise ValueError("至少需要 2 个检查点 (T >= 2)")
    if len(m) != t_steps - 1:
        raise ValueError(f"sample_demands 长度应为 T-1={t_steps - 1}，实际为 {len(m)}")
    if n <= 0:
        raise ValueError("样本数 n 必须为正整数")
    if np.any(m <= 0) or np.any(m > n):
        raise ValueError("sample_demands 必须全部落在 (0, n] 内")

    # 从后向前取后缀最大值构造阶梯保持率
    suffix_max = np.maximum.accumulate(m[::-1])[::-1]
    rho = np.concatenate([[1.0], suffix_max / float(n)])
    step_probs = rho[1:] / rho[:-1]

    extra_a = a[1:]
    full_extra = float(n * np.sum(extra_a))
    exp_extra = float(n * np.sum(extra_a * rho[1:]))
    saving = 1.0 - (exp_extra / full_extra) if full_extra > 0 else 0.0

    return NestedBudgetPlan(
        keep_rates=rho,
        step_continue_probs=step_probs,
        expected_extra_tokens=exp_extra,
        full_extra_tokens=full_extra,
        token_saving_ratio=saving,
        expected_depth=float(np.sum(rho)),
    )


def budget_precision_frontier(
    stage_budgets: Sequence[float],
    stage_weights: Sequence[float],
    n: int,
    budgets: Sequence[float],
) -> BudgetFrontierResult:
    """
    计算预算饱和点 B_sat 与最优预算-精度前沿 eta^*(B)。
    参数：
        stage_budgets: 长度 T 的阶段预算 a_{1:T}
        stage_weights: 长度 T-1 的阶段精度权重 omega_{2:T} > 0（满足 m_t(eta) = omega_t / eta^2）
        n: 校准提示词数量
        budgets: 待评估的额外 token 预算数组 B > 0
    """
    a = np.asarray(stage_budgets, dtype=float)
    w = np.asarray(stage_weights, dtype=float)
    b_arr = np.asarray(budgets, dtype=float)
    if len(w) != len(a) - 1 or np.any(w <= 0):
        raise ValueError("stage_weights 长度必须为 T-1 且严格为正")
    if np.any(b_arr <= 0):
        raise ValueError("budgets 必须严格为正")

    suffix_w = np.maximum.accumulate(w[::-1])[::-1]
    omega_bud = float(np.sum(a[1:] * suffix_w))
    omega_max = float(np.max(w))
    b_sat = float(n * omega_bud / omega_max)
    frontier = np.sqrt(np.maximum(omega_bud / b_arr, omega_max / float(n)))

    return BudgetFrontierResult(
        omega_bud=omega_bud,
        omega_max=omega_max,
        saturation_budget=b_sat,
        budgets=b_arr,
        precision_frontier=frontier,
    )


def simulate_nested_rollout(
    n: int,
    num_checkpoints: int,
    stage_budgets: Sequence[float],
    step_floors: Sequence[float],
    step_prob_fn: Optional[Callable[[int, int, np.ndarray], float]] = None,
    seed: int = 2026,
) -> RolloutLog:
    """
    在离线全深度日志上模拟 Stage 2 可预测随机续采过程：
      - 事前锁定按步下界 step_floors (长度 T-1)，推导出全深度下界 q_{i,t}^{full}；
      - 第 i 条轨迹在第 j 步按可预测概率 e_{i,j} >= step_floors[j] 掷硬币决定是否继续；
      - 若未提供 step_prob_fn，则默认采用 e_{i,j} = step_floors[j]（静态阶梯调度）。
    参数：
        step_prob_fn: 可选函数 (episode_idx, step_j, history_depths) -> e_{i,j} in [step_floors[j], 1]
    """
    a = np.asarray(stage_budgets, dtype=float)
    floors = np.asarray(step_floors, dtype=float)
    if len(a) != num_checkpoints or len(floors) != num_checkpoints - 1:
        raise ValueError("stage_budgets 长度需为 T，step_floors 长度需为 T-1")
    if np.any(floors <= 0.0) or np.any(floors > 1.0):
        raise ValueError("step_floors 必须位于 (0, 1]")

    rng = np.random.default_rng(seed)
    logged_depths = np.zeros(n, dtype=int)
    reach_probs = np.ones((n, num_checkpoints), dtype=float)
    step_probs = np.ones((n, num_checkpoints - 1), dtype=float)

    # 事前锁定非增确定性全深度下界 q_{i,t}^{full} = prod_{j<t} e_{floor,j}
    full_floor_vec = np.concatenate([[1.0], np.cumprod(floors)])
    full_depth_floors = np.broadcast_to(full_floor_vec, (n, num_checkpoints)).copy()

    extra_spent = 0.0
    for i in range(n):
        q_curr = 1.0
        depth = 0
        for j in range(num_checkpoints - 1):
            if step_prob_fn is None:
                e_ij = float(floors[j])
            else:
                e_ij = float(step_prob_fn(i, j, logged_depths[:i]))
                if e_ij < floors[j] - 1e-12 or e_ij > 1.0 + 1e-12:
                    raise ValueError(f"e_{{i,j}}={e_ij} 违反事前锁定下界 [{floors[j]}, 1.0]")
                e_ij = float(np.clip(e_ij, floors[j], 1.0))

            step_probs[i, j] = e_ij
            q_curr *= e_ij
            reach_probs[i, j + 1] = q_curr

            if rng.random() < e_ij:
                depth = j + 1
                extra_spent += float(a[j + 1])
            else:
                break
        logged_depths[i] = depth

    return RolloutLog(
        logged_depths=logged_depths,
        reach_probs=reach_probs,
        step_probs=step_probs,
        full_depth_floors=full_depth_floors,
        extra_tokens_spent=extra_spent,
    )
