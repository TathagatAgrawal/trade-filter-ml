"""Comparison filters and negative controls, all expressed as per-event decisions.

Every filter yields a frame of ``event_id``, ``take`` and ``size`` over the same out-of-sample
events, so the trade ledger prices them identically. The ML filter must beat:

- ``unfiltered``: every signal at full size;
- ``random``: many random filters keeping the same share of signals (a distribution, not a point);
- ``rule``: one hand-written filter (default: trade only when ADX > 20).

Two controls must *fail* (they are retrained elsewhere, see the experiment worker): labels
permuted within each training fold, and features shifted one bar earlier.
"""

import operator
from collections.abc import Iterator

import numpy as np
import pandas as pd

from trade_filter_ml.config.schemas import FrozenModel

OPERATORS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


class RuleFilterConfig(FrozenModel):
    """A one-feature threshold rule."""

    feature: str = "trend_noise__adx"
    op: str = ">"
    threshold: float = 20.0


def unfiltered(event_ids: pd.Series) -> pd.DataFrame:
    """Take every event at full size."""
    return pd.DataFrame({"event_id": event_ids.to_numpy(), "take": True, "size": 1.0})


def rule_filter(table: pd.DataFrame, cfg: RuleFilterConfig) -> pd.DataFrame:
    """Take events where ``feature op threshold`` holds (missing values are skipped)."""
    values = table[cfg.feature]
    take = OPERATORS[cfg.op](values, cfg.threshold) & values.notna()
    return pd.DataFrame(
        {"event_id": table["event_id"].to_numpy(), "take": take.to_numpy(), "size": 1.0}
    )


def random_filters(
    event_ids: pd.Series, coverage: float, n_draws: int, seed: int
) -> Iterator[pd.DataFrame]:
    """Yield ``n_draws`` random filters each taking ``round(coverage * n)`` events at full size."""
    rng = np.random.default_rng(seed)
    n = len(event_ids)
    k = round(coverage * n)
    ids = event_ids.to_numpy()
    for _ in range(n_draws):
        take = np.zeros(n, dtype=bool)
        take[rng.choice(n, size=k, replace=False)] = True
        yield pd.DataFrame({"event_id": ids, "take": take, "size": 1.0})


def percentile_of(value: float, distribution: np.ndarray) -> float:
    """Return the percentage of ``distribution`` strictly below ``value`` (ties count half)."""
    below = np.mean(distribution < value)
    ties = np.mean(distribution == value)
    return float(100.0 * (below + 0.5 * ties))
