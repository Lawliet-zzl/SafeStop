# -*- coding: utf-8 -*-
"""safestop：冻结大语言模型早停安全校准与认证工具包。"""

from .budgeting import (
    BudgetFrontierResult,
    NestedBudgetPlan,
    RolloutLog,
    budget_precision_frontier,
    compute_step_down_schedule,
    simulate_nested_rollout,
)
from .certification import (
    CertificationResult,
    betting_cs_bounds,
    certify_safe_sets,
    compute_ipw_scores,
    estimate_unlabeled_shift_bound,
    freedman_bounds,
    plugin_eb_bounds,
)
from .gates import (
    BaseStoppingGate,
    FixedDepthGate,
    Hist4Gate,
    PlattCalibrator,
    PlattThresholdGate,
    RidgeHistGate,
    SingleStepBinGate,
    TraceDataset,
    build_default_rule_pool,
    cumulative_costs,
)
from .parsers import (
    canonical_decimal,
    extract_boxed,
    parse_clean_numeric,
    parse_multiple_choice,
    parse_strict_numeric,
)
from .pipeline import CalibrationRunOutput, SafeStoppingCalibrator

__all__ = [
    "TraceDataset",
    "BaseStoppingGate",
    "FixedDepthGate",
    "Hist4Gate",
    "RidgeHistGate",
    "SingleStepBinGate",
    "PlattCalibrator",
    "PlattThresholdGate",
    "build_default_rule_pool",
    "cumulative_costs",
    "NestedBudgetPlan",
    "BudgetFrontierResult",
    "RolloutLog",
    "compute_step_down_schedule",
    "budget_precision_frontier",
    "simulate_nested_rollout",
    "CertificationResult",
    "compute_ipw_scores",
    "freedman_bounds",
    "plugin_eb_bounds",
    "betting_cs_bounds",
    "certify_safe_sets",
    "estimate_unlabeled_shift_bound",
    "canonical_decimal",
    "parse_strict_numeric",
    "parse_clean_numeric",
    "extract_boxed",
    "parse_multiple_choice",
    "CalibrationRunOutput",
    "SafeStoppingCalibrator",
]
