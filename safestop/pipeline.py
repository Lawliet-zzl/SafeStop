# -*- coding: utf-8 -*-
"""端到端三阶段安全校准闭环（Algorithm 1: SafeStoppingCalibrator）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .budgeting import NestedBudgetPlan, RolloutLog, compute_step_down_schedule, simulate_nested_rollout
from .certification import (
    CertificationResult,
    betting_cs_bounds,
    certify_safe_sets,
    compute_ipw_scores,
    estimate_unlabeled_shift_bound,
    freedman_bounds,
    plugin_eb_bounds,
)
from .gates import BaseStoppingGate, TraceDataset, build_default_rule_pool, cumulative_costs


@dataclass
class CalibrationRunOutput:
    """三阶段端到端安全校准的完整输出。"""

    rule_pool: Dict[str, BaseStoppingGate]
    subpool_names: List[str]
    budget_plan: NestedBudgetPlan
    rollout_log: RolloutLog
    certification: CertificationResult
    scale_k: float


class SafeStoppingCalibrator:
    """
    三阶段冻结大模型早停安全校准器：
      - Stage 1：在独立 pilot 集上构造并冻结嵌套历史感知规则池 Pi_S subset Pi_F；
      - Stage 2：按阶梯保持率 rho_t^* 锁定确定性到达下界并执行可预测随机续采；
      - Stage 3：计算路径无偏 IPW 得分与联合鞅界，输出内外安全集与相对压缩损失区间，
                 并支持零重跑有标注/无标注解析器迁移。
    """

    def __init__(
        self,
        stage_budgets: Sequence[float],
        token_price: float,
        delta: float = 0.05,
        eps: float = 0.14,
        engine: str = "betting_cs",
        anytime: bool = False,
        min_bin_size: int = 16,
        seed: int = 1515,
    ) -> None:
        if engine not in {"freedman", "plugin_eb", "betting_cs"}:
            raise ValueError("engine 必须是 'freedman' | 'plugin_eb' | 'betting_cs'")
        self.stage_budgets = np.asarray(stage_budgets, dtype=float)
        self.token_price = float(token_price)
        self.delta = float(delta)
        self.eps = float(eps)
        self.engine = engine
        self.anytime = bool(anytime)
        self.min_bin_size = int(min_bin_size)
        self.seed = int(seed)

        # 由阶段预算与 token 单价导出步进成本 kappa_{2:T} 与缩放常数 K = 1 + k_T
        self.step_costs = self.token_price * self.stage_budgets[1:]
        self.cum_costs = cumulative_costs(self.step_costs)
        self.scale_k = float(1.0 + self.cum_costs[-1])

    def _compute_bounds(
        self,
        j_mat: np.ndarray,
        reach_floors: np.ndarray,
        delta: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = self.delta if delta is None else float(delta)
        if self.engine == "freedman":
            return freedman_bounds(j_mat, reach_floors, delta=d)
        if self.engine == "plugin_eb":
            return plugin_eb_bounds(j_mat, reach_floors, delta=d, anytime=self.anytime)
        return betting_cs_bounds(j_mat, reach_floors, delta=d, anytime=self.anytime)

    def fit_and_certify(
        self,
        pilot_data: TraceDataset,
        calib_data: TraceDataset,
        sample_demands: Optional[Sequence[float]] = None,
        custom_pool: Optional[Tuple[Dict[str, BaseStoppingGate], List[str]]] = None,
        b_out: float = 0.0,
        step_prob_fn: Optional[Callable[[int, int, np.ndarray], float]] = None,
    ) -> CalibrationRunOutput:
        """
        执行完整 Stage 1 -> Stage 2 -> Stage 3 流程。
        若提供 custom_pool=(rule_dict, subpool_names)，则跳过 pilot 拟合直接认证预设规则池。
        """
        t_steps = calib_data.num_checkpoints
        n = calib_data.num_samples
        if len(self.stage_budgets) != t_steps:
            raise ValueError(f"stage_budgets 长度 {len(self.stage_budgets)} 与轨迹检查点数 {t_steps} 不一致")

        # Stage 1：构造并冻结规则池
        if custom_pool is None:
            pool, pi_s, _ = build_default_rule_pool(
                pilot_data=pilot_data,
                step_costs=self.step_costs,
                min_bin_size=self.min_bin_size,
                seed=self.seed,
            )
        else:
            pool, pi_s = custom_pool
        rule_names = list(pool.keys())

        # Stage 2：阶梯保持率调度与随机续采
        if sample_demands is None:
            sample_demands = [float(n)] * (t_steps - 1)
        plan = compute_step_down_schedule(self.stage_budgets, sample_demands, n=n)
        rollout = simulate_nested_rollout(
            n=n,
            num_checkpoints=t_steps,
            stage_budgets=self.stage_budgets,
            step_floors=plan.step_continue_probs,
            step_prob_fn=step_prob_fn,
            seed=self.seed + 1,
        )

        # Stage 3：路径无偏 IPW、联合鞅界与安全集分拣
        tau_mat = np.stack([pool[nm].predict_stop_depths(calib_data) for nm in rule_names], axis=0)
        scaled_scores = (calib_data.losses + self.cum_costs[None, :]) / self.scale_k
        j_mat = compute_ipw_scores(
            logged_depths=rollout.logged_depths,
            stop_depths=tau_mat,
            reach_probs=rollout.reach_probs,
            scaled_scores=scaled_scores,
        )

        # 按规则最大可能停止深度（或全深度下界）锁定确定性到达下界 q_{i,pi}
        max_depths = np.max(tau_mat, axis=1)
        q_floors = rollout.full_depth_floors[:, max_depths].T  # (M, n)

        means, lo, hi = self._compute_bounds(j_mat, q_floors)
        cert = certify_safe_sets(
            rule_names=rule_names,
            ipw_means=means,
            lower_bounds=lo,
            upper_bounds=hi,
            eps=self.eps,
            b_out=b_out,
            subpool_names=pi_s,
        )
        return CalibrationRunOutput(
            rule_pool=pool,
            subpool_names=pi_s,
            budget_plan=plan,
            rollout_log=rollout,
            certification=cert,
            scale_k=self.scale_k,
        )

    def transfer_parser_labeled(
        self,
        run_output: CalibrationRunOutput,
        reparsed_calib_data: TraceDataset,
        extra_parser_cost_max: float = 0.0,
        num_checks: int = 2,
    ) -> CertificationResult:
        """
        零重跑有标注离线重解析迁移（Proposition S6）：
        基于已归档的 rollout_log（含全深度下界 q_{i,t}^{full}），按新解析结果重算停时与 IPW 认证，
        无需区间放宽（b_out=0），并按 delta / num_checks 做联合误差修正。
        """
        rule_names = list(run_output.rule_pool.keys())
        rollout = run_output.rollout_log
        k_new = self.scale_k + float(extra_parser_cost_max)
        eps_new = self.eps * (self.scale_k / k_new)

        tau_new = np.stack([run_output.rule_pool[nm].predict_stop_depths(reparsed_calib_data) for nm in rule_names], axis=0)
        scaled_new = (reparsed_calib_data.losses + self.cum_costs[None, :]) / k_new
        j_mat = compute_ipw_scores(
            logged_depths=rollout.logged_depths,
            stop_depths=tau_new,
            reach_probs=rollout.reach_probs,
            scaled_scores=scaled_new,
        )
        max_depths = np.max(tau_new, axis=1)
        q_floors = rollout.full_depth_floors[:, max_depths].T

        means, lo, hi = self._compute_bounds(j_mat, q_floors, delta=self.delta / float(num_checks))
        return certify_safe_sets(
            rule_names=rule_names,
            ipw_means=means,
            lower_bounds=lo,
            upper_bounds=hi,
            eps=eps_new,
            b_out=0.0,
            subpool_names=run_output.subpool_names,
        )

    def transfer_parser_unlabeled(
        self,
        run_output: CalibrationRunOutput,
        old_calib_data: TraceDataset,
        new_answers: np.ndarray,
        extra_parser_cost: float = 0.0,
    ) -> Tuple[CertificationResult, float]:
        """
        零重跑无标注解析器迁移（Eq. (10)）：
        保持停时不变，计算统一偏移上界 b_out 并放宽原置信区间 [L - b_out, U + b_out]。
        """
        rule_names = list(run_output.rule_pool.keys())
        tau_mat = np.stack([run_output.rule_pool[nm].predict_stop_depths(old_calib_data) for nm in rule_names], axis=0)
        _, b_out = estimate_unlabeled_shift_bound(
            old_answers=old_calib_data.answers,
            new_answers=new_answers,
            stop_depths=tau_mat,
            scale_k=self.scale_k,
            extra_parser_cost=extra_parser_cost,
        )
        base_cert = run_output.certification
        transferred = certify_safe_sets(
            rule_names=base_cert.rule_names,
            ipw_means=base_cert.ipw_means,
            lower_bounds=base_cert.lower_bounds,
            upper_bounds=base_cert.upper_bounds,
            eps=self.eps,
            b_out=b_out,
            subpool_names=run_output.subpool_names,
        )
        return transferred, b_out
