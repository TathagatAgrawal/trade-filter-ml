"""Trade ledger, daily P&L booking and trading metrics checked by hand."""

import numpy as np
import pandas as pd
import pytest

from trade_filter_ml.backtest.ledger import (
    build_ledger,
    daily_pnl,
    equity_curve,
    max_drawdown,
    unfiltered_decisions,
)
from trade_filter_ml.evaluation.metrics import strategy_metrics, trade_metrics

DAY = pd.Timestamp("2024-01-01", tz="UTC")


def toy() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return three events and labels with R-multiples +1, -1 and +2 exiting on days 0, 1, 1."""
    events = pd.DataFrame(
        {
            "event_id": ["a", "b", "c"],
            "strategy": "donchian",
            "symbol": "XUSDT",
            "t0": [DAY, DAY, DAY + pd.Timedelta(hours=20)],
            "side": [1, -1, 1],
        }
    )
    labels = pd.DataFrame(
        {
            "event_id": ["a", "b", "c"],
            "t1": [
                DAY + pd.Timedelta(hours=5),
                DAY + pd.Timedelta(hours=30),
                DAY + pd.Timedelta(hours=40),
            ],
            "net_return": [0.01, -0.01, 0.02],
            "r_multiple": [1.0, -1.0, 2.0],
        }
    )
    return events, labels


def test_trade_metrics_by_hand() -> None:
    """R = +1, -1, +2: win rate 2/3, expectancy 2/3 R, profit factor 3, avg win 1.5, avg loss -1."""
    events, labels = toy()
    m = trade_metrics(
        build_ledger(events, labels, unfiltered_decisions(events), "all"), n_signals=3
    )
    assert m["trades"] == 3
    assert m["win_rate"] == pytest.approx(2 / 3)
    assert m["expectancy_r"] == pytest.approx(2 / 3)
    assert m["profit_factor"] == pytest.approx(3.0)
    assert (m["avg_win_r"], m["avg_loss_r"]) == (1.5, -1.0)
    assert m["coverage"] == 1.0


def test_decisions_filter_and_size_trades() -> None:
    """Skipped events leave the ledger; size scales a trade's R."""
    events, labels = toy()
    decisions = pd.DataFrame(
        {"event_id": ["a", "b", "c"], "take": [True, False, True], "size": [1.0, 1.0, 0.5]}
    )
    ledger = build_ledger(events, labels, decisions, "ml")
    assert list(ledger["event_id"]) == ["a", "c"]
    # Per unit of risk: (1 x 1 R + 0.5 x 2 R) / (1 + 0.5).
    assert trade_metrics(ledger)["expectancy_r"] == pytest.approx(2.0 / 1.5)


def test_uniform_downsizing_does_not_change_expectancy() -> None:
    """Halving every position leaves per-trade metrics unchanged (no fake lift from sizing)."""
    events, labels = toy()
    full = build_ledger(events, labels, unfiltered_decisions(events), "all")
    half = full.assign(size=0.5)
    for key in ("expectancy_r", "win_rate", "avg_win_r", "avg_loss_r", "profit_factor"):
        assert trade_metrics(half)[key] == pytest.approx(trade_metrics(full)[key])


def test_daily_pnl_books_at_exit_day() -> None:
    """With 1% risk: day 0 books +1%; day 1 books -1% + 2% = +1%; other days are zero."""
    events, labels = toy()
    ledger = build_ledger(events, labels, unfiltered_decisions(events), "all")
    daily = daily_pnl(ledger, 0.01, DAY, DAY + pd.Timedelta(days=4))
    np.testing.assert_allclose(daily.to_numpy(), [0.01, 0.01, 0.0, 0.0])


def test_max_drawdown_by_hand() -> None:
    """Equity 1, 3, 1, 2, 0 peaks at 3 and troughs at 0: drawdown 3."""
    equity = equity_curve(pd.Series([1.0, 2.0, -2.0, 1.0, -2.0]))
    assert max_drawdown(equity) == pytest.approx(3.0)


def test_strategy_metrics_by_hand() -> None:
    """Daily P&L alternating +1%/-0.5% has positive Sharpe; drawdown is one losing day."""
    daily = pd.Series([0.01, -0.005] * 10)
    m = strategy_metrics(daily, n_trades=20, periods_per_year=365)
    mean, std = daily.mean(), daily.std(ddof=1)
    assert m["sharpe"] == pytest.approx(mean / std * np.sqrt(365))
    assert m["max_drawdown"] == pytest.approx(0.005)
    assert m["trades_per_year"] == pytest.approx(20 / (20 / 365))
