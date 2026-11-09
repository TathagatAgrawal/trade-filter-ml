"""Feature-group framework: context, base classes, the resolved-trades view and the registry.

Every feature describes market or strategy state at the signal bar's close, using only data
available then. Two base classes cover almost every group:

- ``BarFeatureGroup`` computes causal series over one symbol's bars; the framework samples them at
  each event's signal bar (``shift_bars`` earlier for the feature-time-shift control).
- ``FeatureGroup`` computes per-event values directly (side, calendar, strategy state).

Past trade outcomes are reachable only through :class:`ResolvedTrades`, which applies the one rule
that matters: a trade counts only if it exited at or before the signal bar opened.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from trade_filter_ml.config.schemas import FrozenModel
from trade_filter_ml.registry import Registry
from trade_filter_ml.strategies import Strategy
from trade_filter_ml.timeutils import position_of


class GroupParams(FrozenModel):
    """Base for a feature group's parameters."""


class ResolvedTrades:
    """Outcomes of past trades, queryable only as of a time (no open trades can leak in)."""

    def __init__(self, trades: pd.DataFrame) -> None:
        """Index ``trades`` (``event_id``, ``strategy``, ``t1``, ``label``, ``r_multiple``).

        Trades are ordered by exit time with ties broken by ``event_id``, so which of several
        trades exiting on the same bar falls inside a last-N window never depends on other rows
        (an unstable sort would let later trades reorder earlier ties).
        """
        self._by_strategy: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for name, group in trades.groupby("strategy"):
            group = group.sort_values(["t1", "event_id"], kind="stable")
            exits = pd.DatetimeIndex(group["t1"]).asi8
            wins = np.concatenate([[0.0], np.cumsum(group["label"].to_numpy(dtype=float))])
            r = np.concatenate([[0.0], np.cumsum(group["r_multiple"].to_numpy(dtype=float))])
            self._by_strategy[str(name)] = (exits, wins, r)

    def last_n_stats(
        self, strategy: str, as_of: pd.Series, n: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return win rate and mean R of the last ``n`` trades with ``t1 <= as_of`` (NaN if < n)."""
        nan = np.full(len(as_of), np.nan)
        if strategy not in self._by_strategy:
            return nan, nan.copy()
        exits, wins, r = self._by_strategy[strategy]
        k = np.searchsorted(exits, pd.DatetimeIndex(as_of).asi8, side="right")
        enough = k >= n
        lo = np.where(enough, k - n, 0)
        win_rate = np.where(enough, (wins[k] - wins[lo]) / n, np.nan)
        mean_r = np.where(enough, (r[k] - r[lo]) / n, np.nan)
        return win_rate, mean_r


@dataclass(frozen=True)
class FeatureContext:
    """Everything a feature group may read."""

    bars: pd.DataFrame  # all symbols, bars contract
    events: pd.DataFrame  # events to featurize, events contract
    strategies: Mapping[str, Strategy]
    resolved: ResolvedTrades
    bar: pd.Timedelta
    shift_bars: int = 0

    def symbol_bars(self, symbol: str) -> pd.DataFrame:
        """Return one symbol's bars sorted by time with a 0..n-1 index."""
        frame = self.bars[self.bars["symbol"] == symbol]
        return frame.sort_values("open_time").reset_index(drop=True)

    def signal_positions(self, bars: pd.DataFrame, signal_times: pd.Series) -> np.ndarray:
        """Return bar positions of signal bars, moved ``shift_bars`` earlier (clipped at 0)."""
        times = pd.DatetimeIndex(bars["open_time"])
        positions = np.array([position_of(times, t) for t in signal_times], dtype=np.int64)
        return np.clip(positions - self.shift_bars, 0, None)


class FeatureGroup(ABC):
    """A named set of features computed per event."""

    name: ClassVar[str]
    params_model: ClassVar[type[GroupParams]] = GroupParams
    requires_labels: ClassVar[bool] = False

    def __init__(self, params: GroupParams | dict[str, Any] | None = None) -> None:
        """Validate and store parameters."""
        if isinstance(params, GroupParams):
            self.params = params
        else:
            self.params = self.params_model.model_validate(params or {})

    @abstractmethod
    def compute(self, ctx: FeatureContext) -> pd.DataFrame:
        """Return features indexed by ``event_id`` (unprefixed column names)."""


class BarFeatureGroup(FeatureGroup):
    """A feature group defined by causal per-bar series, sampled at each signal bar."""

    @abstractmethod
    def bar_features(self, bars: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
        """Return feature series aligned to ``bars`` (one symbol, sorted, 0..n-1 index)."""

    def compute(self, ctx: FeatureContext) -> pd.DataFrame:
        """Sample the bar series at every event's signal bar."""
        parts = []
        for symbol, events in ctx.events.groupby("symbol", sort=True):
            bars = ctx.symbol_bars(str(symbol))
            series = self.bar_features(bars, ctx)
            positions = ctx.signal_positions(bars, events["signal_time"])
            sampled = series.iloc[positions].reset_index(drop=True)
            sampled.index = pd.Index(events["event_id"].to_numpy(), name="event_id")
            parts.append(sampled)
        return pd.concat(parts)


FEATURE_GROUPS: Registry[type[FeatureGroup]] = Registry("feature group")


def safe_divide(numerator: Any, denominator: Any) -> Any:
    """Divide, returning NaN where the denominator is zero or missing."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    if isinstance(result, pd.Series | pd.DataFrame):
        return result.replace([np.inf, -np.inf], np.nan)
    return np.where(np.isfinite(result), result, np.nan)
