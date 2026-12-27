# -*- coding: utf-8 -*-
"""自包含端到端快速演示脚本（无需下载模型或外部数据集，CPU 秒级运行）。"""

from __future__ import annotations

import numpy as np

from safestop import (
    SafeStoppingCalibrator,
    TraceDataset,
    budget_precision_frontier,
    compute_step_down_schedule,
    parse_clean_numeric,
    parse_strict_numeric,
)


def make_synthetic_reasoning_traces(n: int = 1200, seed: int = 42) -> tuple[TraceDataset, TraceDataset]:
    """
    构造含两类异质题目的三检查点（128 / 256 / 512）合成推理轨迹：
      - 漂移纠错型（drifting）：在 128->256 答案变化，继续到 512 大幅纠错；
      - 稳定过思考型（overthinking）：在 128->256 答案稳定且正确，继续到 512 反而容易翻车。
    同时附带含格式差异（如 "$42" / "x = 42"）的原始试算文本，演示 Strict -> Clean 零重跑解析器迁移。
    """
    rng = np.random.default_rng(seed)
    t_steps = 3
    scores = np.zeros((n, t_steps), dtype=float)
    raw_trials = np.empty((n, t_steps), dtype=object)
    gold = np.full(n, "42", dtype=object)

    # 两类异质题目各占一半，刻意令其在 checkpoint 2 具有相近的置信度分布
    is_drifting = rng.random(n) < 0.50

    for i in range(n):
        base_s = rng.normal(-0.35, 0.20)
        scores[i, 0] = base_s - 0.15
        scores[i, 1] = base_s
        scores[i, 2] = base_s + 0.12

        if is_drifting[i]:
            # 128 与 256 答案不一致，512 纠错至 42
            raw_trials[i, 0] = "12"
            raw_trials[i, 1] = "14" if rng.random() < 0.85 else "42"
            raw_trials[i, 2] = "$42" if rng.random() < 0.12 else ("42" if rng.random() < 0.88 else "15")
        else:
            # 128 与 256 稳定输出 42，512 有概率过度思考翻车为 40
            raw_trials[i, 0] = "42" if rng.random() < 0.85 else "41"
            raw_trials[i, 1] = "x = 42" if rng.random() < 0.15 else "42"
            raw_trials[i, 2] = "40" if rng.random() < 0.35 else "42"

    def build_with_parser(parser_fn) -> TraceDataset:
        ans = np.empty((n, t_steps), dtype=object)
        parsed = np.zeros((n, t_steps), dtype=float)
        losses = np.ones((n, t_steps), dtype=float)
        for i in range(n):
            for t in range(t_steps):
                a = parser_fn(raw_trials[i, t])
                ans[i, t] = a
                parsed[i, t] = 1.0 if a is not None else 0.0
                losses[i, t] = 0.0 if a == gold[i] else 1.0
        return TraceDataset(scores=scores, answers=ans, parsed=parsed, losses=losses, raw_trials=raw_trials)

    return build_with_parser(parse_strict_numeric), build_with_parser(parse_clean_numeric)


def main() -> None:
    print("=== 1. Step-Down Depth Budgeting & Saturation Frontier (Stage 2) ===")
    stage_budgets_4 = [166.0, 166.0, 294.0, 550.0]
    plan = compute_step_down_schedule(stage_budgets=stage_budgets_4, sample_demands=[420, 1200, 300], n=2000)
    frontier = budget_precision_frontier(
        stage_budgets=stage_budgets_4,
        stage_weights=[0.35, 1.00, 0.25],
        n=2000,
        budgets=[4e5, 8e5, 1.2e6, 2.0e6],
    )
    print(f"Step-down keep rates rho*: {np.round(plan.keep_rates, 3)}")
    print(f"Extra calibration token saving vs. full continuation: {plan.token_saving_ratio * 100:.1f}%")
    print(f"Budget saturation point B_sat: {frontier.saturation_budget:,.0f} tokens\n")

    print("=== 2. End-to-End 3-Stage Safe Calibration (Algorithm 1) ===")
    strict_ds, clean_ds = make_synthetic_reasoning_traces(n=1200, seed=42)
    pilot_strict = strict_ds.subset(range(0, 200))
    calib_strict = strict_ds.subset(range(200, 900))
    test_strict = strict_ds.subset(range(900, 1200))

    calibrator = SafeStoppingCalibrator(
        stage_budgets=[166.0, 166.0, 294.0],
        token_price=5e-4,  # 对应 kappa_2=0.083, kappa_3=0.147
        delta=0.05,
        eps=0.12,
        engine="betting_cs",
        seed=1515,
    )
    out = calibrator.fit_and_certify(
        pilot_data=pilot_strict,
        calib_data=calib_strict,
        sample_demands=[700, 525],  # 中点保留率 1.0，深层保留率 0.75
    )

    cert = out.certification
    print(f"Stage 2 extra token saving: {out.budget_plan.token_saving_ratio * 100:.1f}%")
    print(f"Certified inner safe set:   {cert.inner_safe_set}")
    print(f"Selected rule:              {cert.selected_rule} (from_inner={cert.selected_from_inner})")
    print(f"Relative compression [L_R, U_R]: [{cert.compression_interval[0]:.4f}, {cert.compression_interval[1]:.4f}]")

    # 在独立测试集上对比所选规则与单步/固定基线
    for name in ["fixed_step_2", "fixed_step_3", "single_bin", "platt_cutoff", "hist4", "ridge_hist"]:
        j_test = out.rule_pool[name].evaluate_score(test_strict, calibrator.step_costs)
        print(f"  Test score J({name:12s}) = {j_test:.4f}   [{cert.zones[name]}]")

    print("\n=== 3. Zero-Rerun Parser Transfer (Strict -> Clean) ===")
    calib_clean = clean_ds.subset(range(200, 900))
    cert_labeled = calibrator.transfer_parser_labeled(out, reparsed_calib_data=calib_clean, num_checks=2)
    cert_unlabeled, b_out = calibrator.transfer_parser_unlabeled(out, calib_strict, new_answers=calib_clean.answers)
    print(f"Labeled offline re-parsing:  inner_safe={cert_labeled.inner_safe_set}, selected={cert_labeled.selected_rule}")
    print(f"Unlabeled widening (b_out={b_out:.4f}): inner_safe={cert_unlabeled.inner_safe_set}, selected={cert_unlabeled.selected_rule}")


if __name__ == "__main__":
    main()
