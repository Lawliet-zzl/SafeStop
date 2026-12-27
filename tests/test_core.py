# -*- coding: utf-8 -*-
"""safestop 核心模块单元测试。"""

from __future__ import annotations

import unittest
import numpy as np

from demo import make_synthetic_reasoning_traces
from safestop import (
    FixedDepthGate,
    Hist4Gate,
    RidgeHistGate,
    SafeStoppingCalibrator,
    betting_cs_bounds,
    budget_precision_frontier,
    certify_safe_sets,
    compute_ipw_scores,
    compute_step_down_schedule,
    extract_boxed,
    freedman_bounds,
    parse_clean_numeric,
    parse_multiple_choice,
    parse_strict_numeric,
    plugin_eb_bounds,
    simulate_nested_rollout,
)


class TestSafeStopCore(unittest.TestCase):
    def test_step_down_schedule_and_saturation(self) -> None:
        # 复现四检查点非单调需求：(21%, 60%, 15%) -> 阶梯 (1.0, 0.60, 0.60, 0.15) 与 64.5% 节流
        a = [166.0, 166.0, 294.0, 550.0]
        plan = compute_step_down_schedule(a, sample_demands=[420.0, 1200.0, 300.0], n=2000)
        np.testing.assert_allclose(plan.keep_rates, [1.0, 0.60, 0.60, 0.15], atol=1e-12)
        self.assertAlmostEqual(plan.token_saving_ratio, 0.64504950495, places=5)

        fr = budget_precision_frontier(a, [0.35, 1.00, 0.25], n=2000, budgets=[5e5, 1.195e6, 2.5e6])
        self.assertAlmostEqual(fr.saturation_budget, 1_195_000.0, places=3)
        # 超过饱和点后精度前沿进入平台期
        self.assertAlmostEqual(fr.precision_frontier[1], fr.precision_frontier[2], places=8)

    def test_ipw_unbiasedness_and_bounds_tightening(self) -> None:
        rng = np.random.default_rng(123)
        n, t_steps = 800, 3
        true_z = rng.uniform(0.1, 0.9, size=(n, t_steps))
        # 两规则：总是停在深度 1 或总是继续到深度 2
        tau_mat = np.vstack([np.ones(n, dtype=int), np.full(n, 2, dtype=int)])
        rollout = simulate_nested_rollout(
            n=n,
            num_checkpoints=t_steps,
            stage_budgets=[166.0, 166.0, 294.0],
            step_floors=[1.0, 0.6],
            seed=99,
        )
        j_mat = compute_ipw_scores(rollout.logged_depths, tau_mat, rollout.reach_probs, true_z)
        q_floors = np.array([1.0, 0.6])

        _, lo_f, hi_f = freedman_bounds(j_mat, q_floors, delta=0.05)
        _, lo_eb, hi_eb = plugin_eb_bounds(j_mat, q_floors, delta=0.05)
        _, lo_b, hi_b = betting_cs_bounds(j_mat, q_floors, delta=0.05)

        true_means = np.array([np.mean(true_z[:, 1]), np.mean(true_z[:, 2])])
        # 全部三种界均覆盖真实均值，且 Betting-CS 比最坏情况 Freedman 更紧
        for lo, hi in [(lo_f, hi_f), (lo_eb, hi_eb), (lo_b, hi_b)]:
            self.assertTrue(np.all(lo <= true_means + 1e-9))
            self.assertTrue(np.all(true_means <= hi + 1e-9))
        self.assertTrue(np.all((hi_b - lo_b) < (hi_f - lo_f)))

        # 检验随时序贯 Betting-CS 正常运行且返回合法区间
        _, lo_any, hi_any = betting_cs_bounds(j_mat, q_floors, delta=0.05, anytime=True)
        self.assertTrue(np.all(lo_any <= hi_any))

    def test_safe_set_bracketing_and_e2e_pipeline(self) -> None:
        strict_ds, clean_ds = make_synthetic_reasoning_traces(n=600, seed=7)
        pilot = strict_ds.subset(range(0, 150))
        calib = strict_ds.subset(range(150, 450))
        test = strict_ds.subset(range(450, 600))

        cal = SafeStoppingCalibrator(
            stage_budgets=[166.0, 166.0, 294.0],
            token_price=5e-4,
            delta=0.05,
            eps=0.14,
            engine="betting_cs",
            seed=77,
        )
        out = cal.fit_and_certify(pilot, calib, sample_demands=[300, 225])
        cert = out.certification
        self.assertTrue(set(cert.inner_safe_set).issubset(set(cert.outer_safe_set)))
        self.assertIn(cert.selected_rule, cert.outer_safe_set)

        # 验证历史门控在测试集上可正常推理且输出合法停止深度
        for gate_cls in (Hist4Gate, RidgeHistGate):
            g = gate_cls().fit(pilot, cal.step_costs)
            tau = g.predict_stop_depths(test)
            self.assertEqual(tau.shape, (test.num_samples,))
            self.assertTrue(np.all((tau >= 0) & (tau < test.num_checkpoints)))

        # 零重跑有/无标注解析器迁移
        calib_clean = clean_ds.subset(range(150, 450))
        c_lab = cal.transfer_parser_labeled(out, calib_clean, num_checks=2)
        c_unlab, b_out = cal.transfer_parser_unlabeled(out, calib, calib_clean.answers)
        self.assertGreaterEqual(b_out, 0.0)
        self.assertTrue(set(c_lab.inner_safe_set).issubset(set(c_lab.outer_safe_set)))
        self.assertTrue(set(c_unlab.inner_safe_set).issubset(set(c_unlab.outer_safe_set)))

    def test_parsers(self) -> None:
        self.assertEqual(parse_strict_numeric("42."), "42")
        self.assertIsNone(parse_strict_numeric("x = 42"))
        self.assertEqual(parse_clean_numeric("x = $42.00"), "42")
        self.assertEqual(parse_clean_numeric(r"Final: \boxed{1,234.50}"), "1234.5")
        self.assertEqual(extract_boxed(r"Hence \boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        self.assertEqual(parse_multiple_choice("Answer: (B)"), "B")
        self.assertEqual(parse_multiple_choice("3"), "C")


if __name__ == "__main__":
    unittest.main()
