Shared conventions for E1-E5 (each YAML is self-contained; this note only explains the defaults):
- Data: dev period only; the two development strategies; the held-out EMA crossover is excluded.
- Tuning: 100 Optuna trials on purged 5-fold CV over events resolved before the first walk-forward test block.
- Training: quarterly expanding walk-forward from 2021-10-01, 48h embargo, isotonic calibration on the latest 20% of each training window, take the top 50% of signals.
- Controls: unfiltered, 1000 random filters at equal coverage, ADX > 20 rule, label permutation, one-bar feature shift.
- CPCV (6 groups, 2 test groups: 15 folds, 5 paths) for E1 only; it multiplies training cost.
