# -*- coding: utf-8 -*-
"""Stage 1：历史感知早停门控与单步消融基线（Platt、Hist4、Ridge-Hist、SingleStep）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize


@dataclass
class TraceDataset:
    """多检查点分支试算轨迹容器，所有数组第一维均为样本数 n，第二维为检查点数 T。"""

    scores: np.ndarray        # 形状 (n, T)，各检查点试算得分（如平均对数概率）
    answers: np.ndarray       # 形状 (n, T)，解析后的标准答案字符串或 None（object 数组）
    parsed: np.ndarray        # 形状 (n, T)，布尔或 0/1，指示答案是否成功解析
    losses: np.ndarray        # 形状 (n, T)，有界任务损失，取值 [0, 1]
    raw_trials: Optional[np.ndarray] = None  # 可选：形状 (n, T)，原始试算文本，供零重跑重解析使用

    def __post_init__(self) -> None:
        self.scores = np.asarray(self.scores, dtype=float)
        self.answers = np.asarray(self.answers, dtype=object)
        self.parsed = np.asarray(self.parsed, dtype=float)
        self.losses = np.asarray(self.losses, dtype=float)
        if self.scores.ndim != 2:
            raise ValueError("scores 必须是二维数组 (n, T)")
        n, t_steps = self.scores.shape
        for name, arr in [("answers", self.answers), ("parsed", self.parsed), ("losses", self.losses)]:
            if arr.shape != (n, t_steps):
                raise ValueError(f"{name} 形状 {arr.shape} 与 scores {(n, t_steps)} 不一致")
        if self.raw_trials is not None:
            self.raw_trials = np.asarray(self.raw_trials, dtype=object)
            if self.raw_trials.shape != (n, t_steps):
                raise ValueError("raw_trials 形状必须为 (n, T)")

    @property
    def num_samples(self) -> int:
        return int(self.scores.shape[0])

    @property
    def num_checkpoints(self) -> int:
        return int(self.scores.shape[1])

    def subset(self, indices: Sequence[int]) -> "TraceDataset":
        """按索引切片返回子集。"""
        idx = np.asarray(indices)
        return TraceDataset(
            scores=self.scores[idx],
            answers=self.answers[idx],
            parsed=self.parsed[idx],
            losses=self.losses[idx],
            raw_trials=None if self.raw_trials is None else self.raw_trials[idx],
        )

    def agreement(self, step: int) -> np.ndarray:
        """计算检查点 step（0-indexed，step >= 1）与上一步的跨步答案一致性 agree_{i,t}。"""
        if step < 1 or step >= self.num_checkpoints:
            raise ValueError(f"step 必须在 [1, {self.num_checkpoints - 1}] 范围内")
        same = np.array(
            [
                (self.answers[i, step] is not None)
                and (self.answers[i, step - 1] is not None)
                and (self.answers[i, step] == self.answers[i, step - 1])
                for i in range(self.num_samples)
            ],
            dtype=float,
        )
        return self.parsed[:, step] * self.parsed[:, step - 1] * same


class PlattCalibrator:
    """一维逻辑回归 Platt 概率校准器（纯 NumPy/SciPy 实现）。"""

    def __init__(self, l2_reg: float = 1e-4) -> None:
        self.l2_reg = float(l2_reg)
        self.slope_: float = 1.0
        self.intercept_: float = 0.0
        self.mean_: float = 0.0
        self.std_: float = 1.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clip = np.clip(z, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    def fit(self, scores: np.ndarray, correct: np.ndarray) -> "PlattCalibrator":
        """在标量得分与 0/1 正确标签上拟合带轻微 L2 正则的逻辑回归。"""
        x = np.asarray(scores, dtype=float)
        y = np.asarray(correct, dtype=float)
        self.mean_ = float(np.mean(x))
        std = float(np.std(x))
        self.std_ = std if std > 1e-8 else 1.0
        xs = (x - self.mean_) / self.std_

        # 若标签全同则退化为常数概率
        p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        if np.all(y == y[0]):
            self.slope_ = 0.0
            self.intercept_ = float(np.log(p_bar / (1.0 - p_bar)))
            return self

        def obj(params: np.ndarray) -> Tuple[float, np.ndarray]:
            a, b = params[0], params[1]
            logits = a * xs + b
            probs = self._sigmoid(logits)
            eps = 1e-12
            loss = -np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps))
            loss += 0.5 * self.l2_reg * (a * a)
            diff = (probs - y) / len(xs)
            grad_a = float(np.dot(diff, xs) + self.l2_reg * a)
            grad_b = float(np.sum(diff))
            return float(loss), np.array([grad_a, grad_b], dtype=float)

        res = minimize(obj, x0=np.array([1.0, 0.0]), jac=True, method="BFGS")
        self.slope_ = float(res.x[0])
        self.intercept_ = float(res.x[1])
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        xs = (np.asarray(scores, dtype=float) - self.mean_) / self.std_
        return self._sigmoid(self.slope_ * xs + self.intercept_)


class BaseStoppingGate:
    """所有早停门控规则的统一基类，返回 0-indexed 停止检查点 tau in {0, ..., T-1}。"""

    def predict_stop_depths(self, data: TraceDataset) -> np.ndarray:
        raise NotImplementedError

    def evaluate_score(self, data: TraceDataset, step_costs: Sequence[float]) -> float:
        """计算联合误差与成本得分 J(tau) = E[ell_tau + k_tau]。"""
        k_cum = cumulative_costs(step_costs)
        tau = self.predict_stop_depths(data)
        idx = np.arange(data.num_samples)
        return float(np.mean(data.losses[idx, tau] + k_cum[tau]))


def cumulative_costs(step_costs: Sequence[float]) -> np.ndarray:
    """由步进成本 kappa_{2:T}（长度 T-1）构造累计额外成本 k_{1:T}（k_1=0）。"""
    kappa = np.asarray(step_costs, dtype=float)
    return np.concatenate([[0.0], np.cumsum(kappa)])


class FixedDepthGate(BaseStoppingGate):
    """固定在指定检查点 depth（0-indexed）停止的规则。"""

    def __init__(self, depth: int) -> None:
        self.depth = int(depth)

    def predict_stop_depths(self, data: TraceDataset) -> np.ndarray:
        if self.depth < 0 or self.depth >= data.num_checkpoints:
            raise ValueError(f"depth={self.depth} 超出 [0, {data.num_checkpoints - 1}]")
        return np.full(data.num_samples, self.depth, dtype=int)


class Hist4Gate(BaseStoppingGate):
    """
    Stage 1 离散四桶历史门控（Hist4）：
    在检查点 t >= 1 上交叉 (score >= med_t) 与跨步答案一致性 agree_t 构造 2x2 分桶；
    当桶样本数 < min_bin_size 时回退至全体平均净收益；在 t = 0 回退为二桶单步门控。
    支持 T >= 2 检查点的倒推动态规划拟合。
    """

    def __init__(self, min_bin_size: int = 16, gate_first_step: bool = False) -> None:
        self.min_bin_size = int(min_bin_size)
        self.gate_first_step = bool(gate_first_step)
        self.medians_: Dict[int, float] = {}
        self.bin_continue_: Dict[int, Dict[Tuple[int, int], bool]] = {}
        self.fallback_continue_: Dict[int, bool] = {}
        self.num_checkpoints_: int = 0

    def fit(self, data: TraceDataset, step_costs: Sequence[float]) -> "Hist4Gate":
        t_steps = data.num_checkpoints
        kappa = np.asarray(step_costs, dtype=float)
        if len(kappa) != t_steps - 1:
            raise ValueError("step_costs 长度必须等于 T - 1")

        self.num_checkpoints_ = t_steps
        self.medians_.clear()
        self.bin_continue_.clear()
        self.fallback_continue_.clear()

        # 经验倒推 DP 价值 W_{i,T} = ell_{i,T}
        w_next = data.losses[:, t_steps - 1].copy()
        start_step = 0 if (self.gate_first_step or t_steps == 2) else 1

        for t in range(t_steps - 2, start_step - 1, -1):
            med = float(np.median(data.scores[:, t]))
            self.medians_[t] = med
            high = (data.scores[:, t] >= med).astype(int)
            net_gain = data.losses[:, t] - w_next - kappa[t]
            global_cont = bool(np.mean(net_gain) > 0.0)
            self.fallback_continue_[t] = global_cont

            if t >= 1:
                agree = (data.agreement(t) > 0.5).astype(int)
                bin_keys = [(0, 0), (0, 1), (1, 0), (1, 1)]
                table: Dict[Tuple[int, int], bool] = {}
                u_t = np.zeros(data.num_samples, dtype=float)
                for b_hi, b_ag in bin_keys:
                    mask = (high == b_hi) & (agree == b_ag)
                    if int(np.sum(mask)) >= self.min_bin_size:
                        cont = bool(np.mean(net_gain[mask]) > 0.0)
                    else:
                        cont = global_cont
                    table[(b_hi, b_ag)] = cont
                    if cont:
                        u_t[mask] = 1.0
                self.bin_continue_[t] = table
            else:
                # 检查点 0 无前序答案，回退为单步二桶门控
                table = {}
                u_t = np.zeros(data.num_samples, dtype=float)
                for b_hi in (0, 1):
                    mask = high == b_hi
                    if int(np.sum(mask)) >= self.min_bin_size:
                        cont = bool(np.mean(net_gain[mask]) > 0.0)
                    else:
                        cont = global_cont
                    table[(b_hi, 0)] = cont
                    if cont:
                        u_t[mask] = 1.0
                self.bin_continue_[t] = table

            w_next = (1.0 - u_t) * data.losses[:, t] + u_t * (w_next + kappa[t])
        return self

    def predict_stop_depths(self, data: TraceDataset) -> np.ndarray:
        n, t_steps = data.num_samples, data.num_checkpoints
        tau = np.full(n, t_steps - 1, dtype=int)
        active = np.ones(n, dtype=bool)
        for t in range(t_steps - 1):
            if t not in self.bin_continue_:
                continue
            high = (data.scores[:, t] >= self.medians_[t]).astype(int)
            agree = (data.agreement(t) > 0.5).astype(int) if t >= 1 else np.zeros(n, dtype=int)
            table = self.bin_continue_[t]
            cont = np.array([table[(int(high[i]), int(agree[i]))] for i in range(n)], dtype=bool)
            stop_now = active & (~cont)
            tau[stop_now] = t
            active &= cont
        return tau


class RidgeHistGate(BaseStoppingGate):
    """
    Stage 1 平滑岭回归历史门控（Ridge-Hist）：
    使用 5 维标准化特征 (p_Platt, agree_t, p_Platt*agree_t, s_t-s_{t-1}, parse_t)，
    在 t >= 2（四检查点及以上）自动追加前步一致性 agree_{t-1}，截距无惩罚，
    正则化系数 gamma 通过内层 K 折交叉验证选取。
    """

    def __init__(
        self,
        gamma_grid: Sequence[float] = (0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
        cv_folds: int = 5,
        gate_first_step: bool = False,
        seed: int = 1515,
    ) -> None:
        self.gamma_grid = tuple(float(g) for g in gamma_grid)
        self.cv_folds = int(cv_folds)
        self.gate_first_step = bool(gate_first_step)
        self.seed = int(seed)
        self.platt_: Dict[int, PlattCalibrator] = {}
        self.feat_mean_: Dict[int, np.ndarray] = {}
        self.feat_std_: Dict[int, np.ndarray] = {}
        self.w0_: Dict[int, float] = {}
        self.w_: Dict[int, np.ndarray] = {}
        self.kappa_: Dict[int, float] = {}
        self.best_gamma_: Dict[int, float] = {}

    def _build_features(self, data: TraceDataset, step: int, platt: PlattCalibrator) -> np.ndarray:
        p_cal = platt.predict_proba(data.scores[:, step])
        parse_t = data.parsed[:, step]
        if step == 0:
            return np.column_stack([p_cal, parse_t])
        agree_t = data.agreement(step)
        ds = data.scores[:, step] - data.scores[:, step - 1]
        cols = [p_cal, agree_t, p_cal * agree_t, ds, parse_t]
        if step >= 2:
            cols.append(data.agreement(step - 1))
        return np.column_stack(cols)

    @staticmethod
    def _solve_ridge(x_std: np.ndarray, y: np.ndarray, gamma: float) -> Tuple[float, np.ndarray]:
        """截距无惩罚的闭式岭回归求解器。"""
        n, d = x_std.shape
        x_aug = np.column_stack([np.ones(n, dtype=float), x_std])
        reg = np.zeros((d + 1, d + 1), dtype=float)
        reg[1:, 1:] = gamma * np.eye(d, dtype=float)
        theta = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
        return float(theta[0]), theta[1:]

    def _select_gamma_cv(self, x_raw: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
        n = len(y)
        folds = min(self.cv_folds, max(2, n // 4))
        perm = rng.permutation(n)
        fold_ids = np.arange(n) % folds

        best_gamma = self.gamma_grid[0]
        best_mse = float("inf")
        for gamma in self.gamma_grid:
            sq_err = 0.0
            for k in range(folds):
                val_idx = perm[fold_ids == k]
                tr_idx = perm[fold_ids != k]
                mu = np.mean(x_raw[tr_idx], axis=0)
                sd = np.std(x_raw[tr_idx], axis=0)
                sd = np.where(sd > 1e-8, sd, 1.0)
                w0, w = self._solve_ridge((x_raw[tr_idx] - mu) / sd, y[tr_idx], gamma)
                pred = w0 + ((x_raw[val_idx] - mu) / sd) @ w
                sq_err += float(np.sum((y[val_idx] - pred) ** 2))
            mse = sq_err / n
            if mse < best_mse:
                best_mse = mse
                best_gamma = gamma
        return best_gamma

    def fit(self, data: TraceDataset, step_costs: Sequence[float]) -> "RidgeHistGate":
        t_steps = data.num_checkpoints
        kappa = np.asarray(step_costs, dtype=float)
        if len(kappa) != t_steps - 1:
            raise ValueError("step_costs 长度必须等于 T - 1")

        rng = np.random.default_rng(self.seed)
        w_next = data.losses[:, t_steps - 1].copy()
        start_step = 0 if (self.gate_first_step or t_steps == 2) else 1

        for t in range(t_steps - 2, start_step - 1, -1):
            cal = PlattCalibrator().fit(data.scores[:, t], 1.0 - data.losses[:, t])
            self.platt_[t] = cal
            x_raw = self._build_features(data, t, cal)
            target = data.losses[:, t] - w_next

            best_gamma = self._select_gamma_cv(x_raw, target, rng)
            mu = np.mean(x_raw, axis=0)
            sd = np.std(x_raw, axis=0)
            sd = np.where(sd > 1e-8, sd, 1.0)
            x_std = (x_raw - mu) / sd
            w0, w = self._solve_ridge(x_std, target, best_gamma)

            self.feat_mean_[t] = mu
            self.feat_std_[t] = sd
            self.w0_[t] = w0
            self.w_[t] = w
            self.kappa_[t] = float(kappa[t])
            self.best_gamma_[t] = best_gamma

            u_t = ((w0 + x_std @ w) > kappa[t]).astype(float)
            w_next = (1.0 - u_t) * data.losses[:, t] + u_t * (w_next + kappa[t])
        return self

    def predict_stop_depths(self, data: TraceDataset) -> np.ndarray:
        n, t_steps = data.num_samples, data.num_checkpoints
        tau = np.full(n, t_steps - 1, dtype=int)
        active = np.ones(n, dtype=bool)
        for t in range(t_steps - 1):
            if t not in self.w_:
                continue
            x_raw = self._build_features(data, t, self.platt_[t])
            x_std = (x_raw - self.feat_mean_[t]) / self.feat_std_[t]
            pred_gain = self.w0_[t] + x_std @ self.w_[t]
            cont = pred_gain > self.kappa_[t]
            stop_now = active & (~cont)
            tau[stop_now] = t
            active &= cont
        return tau


class SingleStepBinGate(BaseStoppingGate):
    """单步分位数分桶基线（n_bins=4 对应 Single4，n_bins=2 对应 Single2）。"""

    def __init__(self, n_bins: int = 4, min_bin_size: int = 16, gate_first_step: bool = False) -> None:
        self.n_bins = int(n_bins)
        self.min_bin_size = int(min_bin_size)
        self.gate_first_step = bool(gate_first_step)
        self.edges_: Dict[int, np.ndarray] = {}
        self.bin_continue_: Dict[int, np.ndarray] = {}

    def fit(self, data: TraceDataset, step_costs: Sequence[float]) -> "SingleStepBinGate":
        t_steps = data.num_checkpoints
        kappa = np.asarray(step_costs, dtype=float)
        w_next = data.losses[:, t_steps - 1].copy()
        start_step = 0 if (self.gate_first_step or t_steps == 2) else 1
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]

        for t in range(t_steps - 2, start_step - 1, -1):
            edges = np.quantile(data.scores[:, t], qs)
            self.edges_[t] = edges
            b_idx = np.digitize(data.scores[:, t], edges, right=False)
            net_gain = data.losses[:, t] - w_next - kappa[t]
            global_cont = bool(np.mean(net_gain) > 0.0)
            cont_flags = np.zeros(self.n_bins, dtype=bool)
            u_t = np.zeros(data.num_samples, dtype=float)
            for b in range(self.n_bins):
                mask = b_idx == b
                cont = bool(np.mean(net_gain[mask]) > 0.0) if int(np.sum(mask)) >= self.min_bin_size else global_cont
                cont_flags[b] = cont
                if cont:
                    u_t[mask] = 1.0
            self.bin_continue_[t] = cont_flags
            w_next = (1.0 - u_t) * data.losses[:, t] + u_t * (w_next + kappa[t])
        return self

    def predict_stop_depths(self, data: TraceDataset) -> np.ndarray:
        n, t_steps = data.num_samples, data.num_checkpoints
        tau = np.full(n, t_steps - 1, dtype=int)
        active = np.ones(n, dtype=bool)
        for t in range(t_steps - 1):
            if t not in self.bin_continue_:
                continue
            b_idx = np.digitize(data.scores[:, t], self.edges_[t], right=False)
            cont = self.bin_continue_[t][b_idx]
            stop_now = active & (~cont)
            tau[stop_now] = t
            active &= cont
        return tau


class PlattThresholdGate(BaseStoppingGate):
    """基于概率校准与纠错-反转率闭式阈值 theta = (alpha - kappa) / (alpha + beta) 的单步基线。"""

    def __init__(self, gate_first_step: bool = False) -> None:
        self.gate_first_step = bool(gate_first_step)
        self.platt_: Dict[int, PlattCalibrator] = {}
        self.thresholds_: Dict[int, float] = {}

    def fit(self, data: TraceDataset, step_costs: Sequence[float]) -> "PlattThresholdGate":
        t_steps = data.num_checkpoints
        kappa = np.asarray(step_costs, dtype=float)
        start_step = 0 if (self.gate_first_step or t_steps == 2) else 1
        for t in range(t_steps - 2, start_step - 1, -1):
            cal = PlattCalibrator().fit(data.scores[:, t], 1.0 - data.losses[:, t])
            self.platt_[t] = cal
            wrong = data.losses[:, t] > 0.5
            right = ~wrong
            alpha = float(np.mean(1.0 - data.losses[wrong, t + 1])) if np.any(wrong) else 0.0
            beta = float(np.mean(data.losses[right, t + 1])) if np.any(right) else 0.0
            if kappa[t] >= alpha or (alpha + beta) <= 1e-12:
                self.thresholds_[t] = -1.0  # 恒停止
            else:
                self.thresholds_[t] = float((alpha - kappa[t]) / (alpha + beta))
        return self

    def predict_stop_depths(self, data: TraceDataset) -> np.ndarray:
        n, t_steps = data.num_samples, data.num_checkpoints
        tau = np.full(n, t_steps - 1, dtype=int)
        active = np.ones(n, dtype=bool)
        for t in range(t_steps - 1):
            if t not in self.thresholds_:
                continue
            prob = self.platt_[t].predict_proba(data.scores[:, t])
            cont = prob < self.thresholds_[t]
            stop_now = active & (~cont)
            tau[stop_now] = t
            active &= cont
        return tau


def build_default_rule_pool(
    pilot_data: TraceDataset,
    step_costs: Sequence[float],
    min_bin_size: int = 16,
    seed: int = 1515,
) -> Tuple[Dict[str, BaseStoppingGate], List[str], List[str]]:
    """
    在独立 pilot 集上构造并冻结嵌套候选规则池 Pi_S subset Pi_F = Pi。
    返回 (规则字典, 单步子池键列表 Pi_S, 全部规则键列表 Pi_F)。
    """
    t_steps = pilot_data.num_checkpoints
    pool: Dict[str, BaseStoppingGate] = {}
    pi_s: List[str] = []

    # 固定深度基线
    for d in range(t_steps):
        name = f"fixed_step_{d + 1}"
        pool[name] = FixedDepthGate(depth=d)
        pi_s.append(name)

    # 单步分数与概率校准基线
    s_gate = SingleStepBinGate(n_bins=4 if t_steps == 3 else 2, min_bin_size=min_bin_size).fit(pilot_data, step_costs)
    pool["single_bin"] = s_gate
    pi_s.append("single_bin")

    p_gate = PlattThresholdGate().fit(pilot_data, step_costs)
    pool["platt_cutoff"] = p_gate
    pi_s.append("platt_cutoff")

    # 历史感知门控（Stage 1 核心）
    h_gate = Hist4Gate(min_bin_size=min_bin_size).fit(pilot_data, step_costs)
    pool["hist4"] = h_gate

    r_gate = RidgeHistGate(seed=seed).fit(pilot_data, step_costs)
    pool["ridge_hist"] = r_gate

    pi_f = list(pool.keys())
    return pool, pi_s, pi_f
