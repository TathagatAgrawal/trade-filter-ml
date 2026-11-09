# Pre-registration: final holdout run

Committed on November 9, 2026, before any holdout data was loaded. The commit that adds this file is the evidence that the configuration below was frozen first. The code refuses to load holdout data until this file is committed and the working tree is clean.

## Frozen configuration

- Code: the commit that adds this file.
- Experiment config: `configs/experiments/final.yaml` as committed with this file.
- Model family: LightGBM (carried forward from E1 by the rule written before E1; chosen again for the final run).
- Features: all 44 features in 10 groups (`configs/features.yaml`), one-bar look-back only, no shift.
- Training scope: one model per strategy, pooled across the five instruments.
- Calibration: Platt scaling, fitted on the most recent 20% of each training window (purged).
- Decision rule: take trades with calibrated probability above 0.5, sized linearly from 0 at p = 0.5 to a full position at p = 0.65.
- Tuning: Optuna, 100 trials, log loss, purged 5-fold CV, on events resolved before the first holdout block minus the 48-hour embargo (that is, the whole development period).
- Retraining: quarterly, expanding window, 48-hour embargo; the first test block starts 2025-01-01.
- Labels and costs: ±1.5 ATR(14) barriers, 48-bar vertical barrier, path-aware labels; 5 bps fee + 2 bps slippage per side; robustness at 2x.

## Holdout

- Period: 2025-01-01 to 2026-11-01 (exclusive), all five instruments (BTC, ETH, BNB, XRP, SOL against USDT, 1-hour bars).
- Strategies: Donchian breakout and Bollinger + RSI fade (development), and the EMA(20/50) crossover, held out until now and never used for design or tuning.
- Run once. Any rerun, and the reason for it, will be reported.

## Success criteria

Evaluated mechanically by `trade_filter_ml.evaluation.criteria` for each strategy on its holdout trades:

1. **Expectancy lift**: the 95% stationary-bootstrap interval for the change in average R per unit of risk (filtered minus unfiltered) lies above zero.
2. **Beats random**: the filter beats at least 95% of random filters keeping the same share of trades.
3. **Drawdown**: maximum drawdown is no more than 25% deeper than unfiltered.
4. **Holds at 2x costs**: the expectancy improvement stays positive with trading costs doubled.
5. **CPCV paths**: the improvement appears on at least two thirds of combinatorial purged CV paths. The holdout is a single path, so this criterion is computed with the frozen configuration on the development period.
6. **Calibrated**: expected calibration error of the holdout probabilities is at most 0.05.

The study counts as a success if criteria 1–4 and 6 pass on the holdout for at least one development strategy **and** criterion 1 passes for the held-out EMA crossover. Anything less is reported as a partial or null result, with the failed criteria named.

## Controls that must fail

- Labels shuffled within each training fold: holdout AUC near 0.5 and no lift.
- Features one bar stale: performance should not improve.

## Expectation, stated in advance

From the development-period experiments: a small improvement in the average trade, clearer for Donchian than for Bollinger + RSI, and probably not enough to make any strategy reliably profitable. A null result is a valid outcome and will be reported as such.
