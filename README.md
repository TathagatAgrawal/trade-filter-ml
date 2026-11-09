# trade-filter-ml

Can a model trained only on information available when a simple trading rule fires predict whether that trade ends profitable after costs, well enough to beat both the unfiltered rule and a random filter that keeps the same share of trades?

This repository is a leakage-safe meta-labeling pipeline built to answer that question honestly: triple-barrier labels with overlap-aware weights, purged and embargoed validation, nested tuning, negative controls, deflated Sharpe and PBO, and a holdout that the code refuses to touch until the configuration is pre-registered.

## Status

Complete: development experiments E1–E5 and the one-time, pre-registered holdout test (Jan 2025 – Oct 2026). **Read the [experiment report](reports/experiment-report.md)** for the design, results and plots in plain language; the pre-registration is [`preregistration.md`](preregistration.md).

**Holdout result: null.** The frozen filter (LightGBM, Platt-calibrated, sized by confidence) improved the average trade for all three strategies, including the EMA crossover never used in development, but no improvement is distinguishable from zero, so the pre-registered success criteria are not met.

| Holdout, change in R per unit of risk (95% interval) | Donchian breakout | Bollinger + RSI fade | EMA crossover (held out) |
| --- | --- | --- | --- |
| Filtered minus unfiltered | +0.067 (−0.014 to +0.146) | +0.035 (−0.068 to +0.174) | +0.042 (−0.031 to +0.142) |
| Development estimate | +0.129 | +0.057 | n/a |
| Ranking skill (AUC, 0.5 = chance) | 0.52 | 0.52 | 0.50 |

In development, a small signal (volatility, trend-vs-noise and volume at the moment of the signal) beat random filters of the same size; on the holdout it pointed the same way at about half the size and could not be confirmed. Neither the filter nor any setting tested makes these strategies reliably profitable after costs.

## Quickstart

```bash
brew install libomp            # macOS only: LightGBM's OpenMP runtime
uv sync
make check                     # lint, types, tests (about 200, incl. look-ahead and leakage tests)
make data                      # download Binance klines (checksum-verified), clean, quality report
make events label baseline dataset
make smoke                     # synthetic null and planted worlds: must find only the plant
make e1                        # then e2..e5; reports land in reports/experiments/
uv run trade-filter-ml run configs/experiments/e1_model_family.yaml --dry-run   # list jobs only
```

`make all` reproduces the development study end to end. The holdout run (`make final`) is a deliberate separate step: it is refused unless `preregistration.md` (template in `design/preregistration-template.md`) is committed and the working tree is clean.

## The study

- **Data**: BTC, ETH, BNB, XRP and SOL against USDT, 1-hour Binance spot bars. Dev period Sep 2020 – Dec 2024; holdout Jan 2025 – Oct 2026.
- **Primary strategies** (fixed textbook parameters): Donchian(55) breakout and Bollinger(20, 2) + RSI(14) fade for development; EMA(20/50) crossover held out until the final run. Signals fire on the bar's close and fill at the next bar's open.
- **Labels**: symmetric ±1.5 ATR(14) barriers and a 48-bar vertical barrier, walked on bar highs and lows, net of 14 bps round-trip costs. vectorbt's independent stop engine reproduces these labels exactly; the close-based fynance labeler is kept as a cross-check.
- **Features**: 44 causal, scale-free features in 10 groups (returns, volatility, trend vs noise, classic indicators, volume and flow, trigger strength, strategy state, calendar, side, BTC context).
- **Models**: base rate, L1/L2 logistic regression, random forest, LightGBM and a small PyTorch MLP (Apple MPS when available), tuned with Optuna on purged inner CV.
- **Validation**: quarterly expanding walk-forward with a 48-hour embargo; calibration and decision thresholds fitted on a purged recent slice; combinatorial purged CV paths; frozen holdout.
- **Evaluation**: expectancy in R, Sharpe and drawdown from one shared trade ledger, against unfiltered, 1,000 random filters at equal coverage and an ADX > 20 rule; label-permutation and feature-shift controls; stationary-bootstrap intervals, deflated Sharpe, PBO and pre-registered pass/fail criteria.

| Experiment | Question |
| --- | --- |
| E1 `e1_model_family.yaml` | Is there learnable signal, and which model family finds it? |
| E2 `e2_feature_groups.yaml` | Which feature groups matter? |
| E3 `e3_training_scope.yaml` | One model per strategy, or one pooled model? |
| E4 `e4_decision_rule.yaml` | Which calibration and decision rule turn probabilities into trades? |
| E5 `e5_tuning_budget.yaml` | How much does tuning help, and how much does it overfit? |

## Guards built into the code

| Pitfall | Guard |
| --- | --- |
| Look-ahead in signals or features | Entry at next bar's open; tests perturb all future bars and require identical past events, labels and features |
| Strategy-state leakage | Past outcomes reachable only through `ResolvedTrades`, which counts trades exited before the signal |
| Label leakage across folds | Purge and embargo on calendar time across all symbols; splitters tested against a reference purge |
| Full-sample preprocessing | Imputer and scaler fitted inside each training fold |
| Tuning on the holdout | `load_bars("holdout")` raises unless it is a final run with a committed preregistration and a clean tree; the held-out strategy is likewise blocked |
| Many trials, one reported | Every Optuna trial is logged; deflated Sharpe and PBO in every report |
| torch and LightGBM in one process | They segfault together on macOS: each experiment job runs in its own spawned process, and tests enforce it |

## Extending

Each extension point is one file plus one config entry, and the shared test suites pick it up automatically.

- **Strategy**: subclass `Strategy` in `src/trade_filter_ml/strategies/`, register it, add `configs/strategies/<name>.yaml`.
- **Feature group**: subclass `BarFeatureGroup` or `FeatureGroup` in `src/trade_filter_ml/features/groups/`, register it, list it in `configs/features.yaml`.
- **Model**: register a `ModelSpec` in `src/trade_filter_ml/models/zoo/` and add `configs/models/<name>.yaml` with defaults and a search space.
- **Calibrator, decision rule, splitter**: implement the protocol and register it.
- **Experiment**: write a YAML in `configs/experiments/` (explicit variants or a `grid`).

## Layout

```text
configs/            base, labeling, features, strategies/, models/, experiments/
design/             implementation plan and pre-registration template
src/trade_filter_ml/
  data/             download, clean, validate, guarded access
  indicators/ strategies/ events/ labeling/ features/ dataset/
  validation/ models/ calibration/ decision/ tuning/ training/
  backtest/         trade ledger, vectorbt cross-check, unfiltered baseline
  evaluation/       metrics, controls, statistics, SHAP, criteria
  experiments/      config, spawned workers, evaluation, reports, runner
  tracking/         run provenance and MLflow (local SQLite)
  synthetic/        null and planted markets for controls and smoke tests
tests/              mirrors src/; isolated tests run in a fresh interpreter
```

See `design/implementation-plan.md` for the design, the decisions taken along the way and the reasons for them.

## Engineering notes

- Python 3.13, pandas 3, managed with uv; the lockfile covers macOS arm64 and Linux x86_64.
- LightGBM on macOS needs `brew install libomp`.
- Experiment runs are tracked in a local MLflow store (`mlflow.db`); browse with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
