"""Build the feature table for a set of events from the configured feature groups."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from trade_filter_ml.config import FeatureConfig
from trade_filter_ml.features import groups as _groups  # noqa: F401  (registers built-in groups)
from trade_filter_ml.features.base import FEATURE_GROUPS, FeatureContext, ResolvedTrades
from trade_filter_ml.strategies import Strategy

SEPARATOR = "__"


def resolved_trades(events: pd.DataFrame, labels: pd.DataFrame) -> ResolvedTrades:
    """Return the past-outcomes view built from labeled events."""
    trades = events[["event_id", "strategy"]].merge(
        labels[["event_id", "t1", "label", "r_multiple"]], on="event_id"
    )
    return ResolvedTrades(trades)


def build_features(
    events: pd.DataFrame,
    bars: pd.DataFrame,
    labels: pd.DataFrame,
    strategies: Mapping[str, Strategy],
    cfg: FeatureConfig,
    bar: pd.Timedelta,
) -> pd.DataFrame:
    """Return ``event_id`` plus one ``group__feature`` column per feature, in event order.

    ``labels`` feed only the strategy-state group, through :class:`ResolvedTrades`, which exposes
    a trade's outcome only to events signaled at or after its exit.
    """
    ctx = FeatureContext(
        bars=bars,
        events=events,
        strategies=strategies,
        resolved=resolved_trades(events, labels),
        bar=bar,
        shift_bars=cfg.shift_bars,
    )
    blocks = []
    for name in cfg.groups:
        group = FEATURE_GROUPS.get(name)(cfg.params.get(name))
        block = group.compute(ctx)
        block.columns = [f"{name}{SEPARATOR}{c}" for c in block.columns]
        blocks.append(block)
    table = pd.concat(blocks, axis=1).reindex(events["event_id"].to_numpy())
    table = table.astype(float).replace([np.inf, -np.inf], np.nan)
    return table.rename_axis("event_id").reset_index()


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return the namespaced feature columns of a frame."""
    return [c for c in frame.columns if SEPARATOR in c]


def columns_in_groups(frame: pd.DataFrame, groups: list[str] | tuple[str, ...]) -> list[str]:
    """Return feature columns belonging to the given groups (for ablations)."""
    return [c for c in feature_columns(frame) if c.split(SEPARATOR, 1)[0] in groups]
