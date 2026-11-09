# Pre-registration (template)

Copy this file to `preregistration.md` at the repository root, fill it in after E1–E5 and before the holdout run, and commit it. Its commit timestamp is the evidence that the configuration was frozen before the holdout was seen. The runner refuses holdout data unless `preregistration.md` is committed and the working tree is clean.

## Frozen configuration

- Commit of the code used for the final run:
- `configs/experiments/final.yaml` (paste or reference the committed version):
- Model family (from E1):
- Feature groups (from E2):
- Training scope (from E3):
- Calibrator and decision rule (from E4):
- Tuning objective and trial budget (from E5):
- Retraining cadence: quarterly, expanding window, 48h embargo
- Costs: 5 bps fee + 2 bps slippage per side; robustness at 2x

## Holdout

- Period: 2025-01-01 to 2026-11-01 (exclusive), all five instruments
- Strategies: Donchian breakout and Bollinger+RSI fade (development), EMA crossover (held out, never used for design or tuning)
- Run once. Any rerun, and the reason for it, is reported.

## Success criteria (all evaluated by `trade_filter_ml.evaluation.criteria`)

1. Net expectancy per trade is higher than the unfiltered strategy, with a 95% stationary-bootstrap interval for the difference that excludes zero.
2. The ML filter beats the 95th percentile of the random-filter distribution at the same coverage.
3. Maximum drawdown is not worse than unfiltered by more than 25%.
4. The improvement holds on the held-out strategy, at 2x costs, and on at least two thirds of CPCV paths.
5. Expected calibration error is at most 0.05, so probability-based sizing is meaningful.

## Controls that must fail

- Label permutation within each fold: AUC near 0.5, no lift.
- Features shifted one bar: performance should drop.

## If the criteria are not met

Report which criteria failed, what the controls showed, and the best explanation. A documented null result is a valid outcome.
