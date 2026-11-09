"""Event-level trade ledger: the single source of truth for trading metrics.

Every filter (unfiltered, random, rule, ML) produces a decision per event, and the ledger turns the
taken events into trades with one shared sizing rule: a full-size trade risks ``risk_per_trade``
of capital at its stop, so its P&L is ``size × risk_per_trade × r_multiple``. P&L is booked on the
exit day and summed without compounding, which keeps filters directly comparable even when many
trades overlap.
"""

import numpy as np
import pandas as pd

TRADE_COLUMNS = (
    "event_id",
    "strategy",
    "symbol",
    "t0",
    "t1",
    "side",
    "size",
    "net_return",
    "r_multiple",
    "filter_name",
)


def unfiltered_decisions(events: pd.DataFrame) -> pd.DataFrame:
    """Return decisions that take every event at full size."""
    return pd.DataFrame({"event_id": events["event_id"], "take": True, "size": 1.0})


def build_ledger(
    events: pd.DataFrame,
    labels: pd.DataFrame,
    decisions: pd.DataFrame,
    filter_name: str,
) -> pd.DataFrame:
    """Return one trade row per labeled event that the decisions take with positive size."""
    joined = events.merge(labels, on="event_id", validate="one_to_one").merge(
        decisions, on="event_id", validate="one_to_one"
    )
    taken = joined[joined["take"] & (joined["size"] > 0)]
    trades = taken.assign(filter_name=filter_name)[list(TRADE_COLUMNS)]
    return trades.sort_values("t1", ignore_index=True)


def daily_pnl(
    ledger: pd.DataFrame,
    risk_per_trade: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.Series:
    """Return P&L as a fraction of capital per calendar day in ``[start, end)``, booked at exit."""
    days = pd.date_range(start.floor("D"), end.ceil("D"), freq="D", inclusive="left")
    pnl = ledger["size"] * risk_per_trade * ledger["r_multiple"]
    by_day = pnl.groupby(ledger["t1"].dt.floor("D")).sum()
    by_day.index = pd.DatetimeIndex(by_day.index).as_unit("ns")
    return by_day.reindex(days.as_unit("ns"), fill_value=0.0).rename("pnl")


def equity_curve(daily: pd.Series) -> pd.Series:
    """Return cumulative P&L (non-compounded) as a fraction of starting capital."""
    return daily.cumsum().rename("equity")


def max_drawdown(equity: pd.Series) -> float:
    """Return the largest peak-to-trough fall of the equity curve (a positive number)."""
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity.to_numpy()]))[1:]
    return float((peak - equity.to_numpy()).max(initial=0.0))
