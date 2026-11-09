"""Statistics that separate an improvement from luck.

- ``bootstrap_difference``: stationary block bootstrap over days of the difference between two
  filters' expectancy (R per trade) and Sharpe, giving a confidence interval that respects serial
  dependence and trade overlap.
- ``deflated_sharpe``: probability the Sharpe exceeds what the best of ``n_trials`` would reach
  by luck (purgedcv implementation).
- ``pbo``: probability of backtest overfitting across an experiment's variants, via CSCV.
- ``cpcv_path_share``: share of combinatorial backtest paths on which the filter beats unfiltered.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from trade_filter_ml.backtest.ledger import daily_pnl


def daily_frame(
    ledger: pd.DataFrame, risk: float, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Return per-day P&L, summed R and trade count, booked at exit."""
    pnl = daily_pnl(ledger, risk, start, end)
    r = ledger["size"] * ledger["r_multiple"]
    day = ledger["t1"].dt.floor("D")
    day = pd.DatetimeIndex(day).as_unit("ns")
    r_sum = r.groupby(day).sum().reindex(pnl.index, fill_value=0.0)
    count = ledger["size"].groupby(day).sum().reindex(pnl.index, fill_value=0.0)
    return pd.DataFrame({"pnl": pnl, "r_sum": r_sum, "n": count})


def expectancy(frame: pd.DataFrame) -> float:
    """Return size-weighted mean R per trade over the days in ``frame``."""
    n = frame["n"].sum()
    return float(frame["r_sum"].sum() / n) if n > 0 else float("nan")


def sharpe(frame: pd.DataFrame, periods_per_year: int = 365) -> float:
    """Return the annualized Sharpe ratio of daily P&L."""
    std = frame["pnl"].std(ddof=1)
    return float(frame["pnl"].mean() / std * np.sqrt(periods_per_year)) if std > 0 else float("nan")


@dataclass(frozen=True)
class Interval:
    """A point estimate with a two-sided bootstrap confidence interval."""

    estimate: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        """Return whether the whole interval lies on one side of zero."""
        return bool(self.low > 0 or self.high < 0)


def bootstrap_difference(
    a: pd.DataFrame,
    b: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    block_days: int = 20,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Return ``statistic(a) - statistic(b)`` with a stationary-bootstrap interval over days.

    ``a`` and ``b`` are daily frames on the same calendar; days are resampled jointly so the
    comparison keeps their common market shocks.
    """
    from arch.bootstrap import StationaryBootstrap

    if not a.index.equals(b.index):
        raise ValueError("daily frames must share the same calendar")
    estimate = statistic(a) - statistic(b)
    positions = np.arange(len(a))
    boot = StationaryBootstrap(block_days, positions, seed=seed)
    diffs = []
    for (sample,), _ in boot.bootstrap(n_boot):
        idx = np.asarray(sample)
        diffs.append(statistic(a.iloc[idx]) - statistic(b.iloc[idx]))
    values = np.asarray(diffs, dtype=float)
    values = values[np.isfinite(values)]
    tail = (1 - level) / 2
    low, high = np.quantile(values, [tail, 1 - tail]) if len(values) else (np.nan, np.nan)
    return Interval(float(estimate), float(low), float(high))


def deflated_sharpe(
    daily_pnl_values: np.ndarray, n_trials: int, trial_sharpes: np.ndarray, periods_per_year: int
) -> float:
    """Return the deflated Sharpe ratio (a probability) given every trial's Sharpe estimate."""
    import purgedcv

    finite = trial_sharpes[np.isfinite(trial_sharpes)]
    # Per-period Sharpe variance across trials; tiny floor when only one trial exists.
    var = float(np.var(finite / np.sqrt(periods_per_year), ddof=1)) if len(finite) > 1 else 1e-6
    return float(
        purgedcv.deflated_sharpe_ratio(
            np.asarray(daily_pnl_values, dtype=float), max(n_trials, 1), max(var, 1e-12)
        )
    )


def pbo(returns: pd.DataFrame, n_splits: int = 16) -> float:
    """Return the probability of backtest overfitting for variants (columns) over days (rows)."""
    import purgedcv

    if returns.shape[1] < 2 or len(returns) < 2 * n_splits:
        return float("nan")
    # purgedcv expects (n_configs, n_obs): one row per variant.
    result = purgedcv.probability_of_backtest_overfitting(returns.to_numpy().T, n_splits=n_splits)
    return float(result.pbo)


def cpcv_path_share(path_gaps: np.ndarray) -> float:
    """Return the share of CPCV paths on which the filter's expectancy beat unfiltered."""
    finite = path_gaps[np.isfinite(path_gaps)]
    return float(np.mean(finite > 0)) if len(finite) else float("nan")
