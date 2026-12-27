# SafeStop

A lightweight Python toolkit for **safe early-stopping calibration and certification** in frozen reasoning language models.

It implements a unified three-stage workflow under a combined error-and-cost objective:
1. **Stage 1 (History-Aware Gating):** Discrete $2\times 2$ score-and-agreement gating (`Hist4Gate`), smooth ridge-regularized history gating (`RidgeHistGate`), and single-step baselines (`SingleStepBinGate`, `PlattThresholdGate`).
2. **Stage 2 (Nested Depth Budgeting):** Minimum-compute step-down keep-rate schedules (`compute_step_down_schedule`), budget-precision frontiers and saturation points (`budget_precision_frontier`), and predictable randomized rollout logging (`simulate_nested_rollout`).
3. **Stage 3 (Safe Certification & Zero-Rerun Parser Transfer):** Unbiased pathwise inverse probability weighting (`compute_ipw_scores`), joint martingale bounds (`freedman_bounds`, `plugin_eb_bounds`, `betting_cs_bounds` with anytime batch addition), inner/outer safe-set sorting (`certify_safe_sets`), and labeled/unlabeled zero-rerun parser updates (`SafeStoppingCalibrator`).

An optional prefix-restoring branch-trial runner (`PrefixRestoringBranchRunner`) is also included for collecting read-only KV-forked traces from frozen HuggingFace causal LMs.

## Structure

```text
SafeStop/
├── safestop/
│   ├── gates.py          # TraceDataset, PlattCalibrator, Hist4Gate, RidgeHistGate, single-step baselines
│   ├── budgeting.py      # Step-down keep-rate schedule, budget saturation frontier, nested rollout logger
│   ├── certification.py  # Pathwise IPW, Freedman / Plug-in EB / Betting-CS bounds, safe-set & parser shift
│   ├── parsers.py        # Strict/clean numeric parsers, balanced \boxed{} extractor, multiple-choice parser
│   ├── pipeline.py       # End-to-end 3-stage SafeStoppingCalibrator & zero-rerun parser transfer
│   └── branch_trial.py   # Optional frozen HuggingFace LLM prefix-restoring branch-trial collector
├── demo.py               # Self-contained quickstart demo (runs in ~1 second on CPU)
├── tests/
│   └── test_core.py      # Unit tests for all three stages and parsers
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Installation

Core calibration and certification require only `numpy` and `scipy`:

```bash
git clone https://github.com/Lawliet-zzl/SafeStop.git
cd SafeStop
pip install -r requirements.txt
```

To install as an editable package (add `[llm]` if you want to collect new traces from HuggingFace models):

```bash
pip install -e .
# Optional, only for PrefixRestoringBranchRunner:
pip install -e ".[llm]"
```

## Quick Start

Run the self-contained end-to-end demo (no model or dataset downloads needed):

```bash
python demo.py
```

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

## Minimal Usage

### 1. Compute Minimum-Compute Step-Down Keep Rates & Budget Saturation

```python
from safestop import budget_precision_frontier, compute_step_down_schedule

stage_budgets = [166.0, 166.0, 294.0, 550.0]  # token budgets a_{1:4}
plan = compute_step_down_schedule(
    stage_budgets=stage_budgets,
    sample_demands=[420, 1200, 300],          # effective sample targets m_{2:4}
    n=2000,
)
print("Keep rates rho*:", plan.keep_rates)    # [1.0, 0.6, 0.6, 0.15]
print(f"Extra token saving: {plan.token_saving_ratio:.1%}")

frontier = budget_precision_frontier(
    stage_budgets=stage_budgets,
    stage_weights=[0.35, 1.00, 0.25],
    n=2000,
    budgets=[4e5, 8e5, 1.2e6, 2.0e6],
)
print(f"Budget saturation point B_sat = {frontier.saturation_budget:,.0f} tokens")
```

### 2. End-to-End 3-Stage Calibration, Safe Certification & Zero-Rerun Parser Transfer

```python
from safestop import SafeStoppingCalibrator, TraceDataset

# pilot_data, calib_data: TraceDataset(scores, answers, parsed, losses) with shape (n, T)
calibrator = SafeStoppingCalibrator(
    stage_budgets=[166.0, 166.0, 294.0],
    token_price=5e-4,
    delta=0.05,
    eps=0.14,
    engine="betting_cs",   # 'betting_cs' | 'plugin_eb' | 'freedman'
    anytime=False,         # set True for sequential batch addition
)

run = calibrator.fit_and_certify(
    pilot_data=pilot_data,
    calib_data=calib_data,
    sample_demands=[calib_data.num_samples, int(0.75 * calib_data.num_samples)],
)
cert = run.certification
print("Inner safe set:", cert.inner_safe_set)
print("Selected rule:", cert.selected_rule, "| from inner:", cert.selected_from_inner)
print("Relative compression [L_R, U_R]:", cert.compression_interval)

# Zero-rerun parser update (labeled offline re-parsing)
cert_new = calibrator.transfer_parser_labeled(run, reparsed_calib_data=calib_clean, num_checks=2)

# Zero-rerun parser update (unlabeled interval widening)
cert_wide, b_out = calibrator.transfer_parser_unlabeled(run, calib_data, new_answers=calib_clean.answers)
```

### 3. Collect Prefix-Restoring Branch Trials from a Frozen HuggingFace LLM (Optional)

```python
from safestop.branch_trial import PrefixRestoringBranchRunner
from safestop.parsers import parse_clean_numeric

runner = PrefixRestoringBranchRunner(
    model_name_or_path="Qwen/Qwen3-1.7B",
    cue_text="</think>\n\nFinal numeric answer:",
)
records = runner.collect_trace(
    prompt_text="Solve the math problem and give only the final number: ...",
    checkpoints=[128, 256, 512],
    parser=parse_clean_numeric,
)
for r in records:
    print(r.checkpoint_tokens, r.parsed_answer, f"logp={r.mean_logprob:.3f}")
```

## License

MIT License. See [LICENSE](LICENSE).
