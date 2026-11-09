"""The unfiltered strategy baseline: every event taken at full size, after costs.

The brief requires this before any modeling: trade count, win rate, expectancy, Sharpe and
drawdown per strategy. A meta-model can only filter an edge that exists, so a strategy that is
unprofitable here is still worth studying, but the reader must see that first.
"""

import pandas as pd

from trade_filter_ml.backtest.ledger import build_ledger, daily_pnl, unfiltered_decisions
from trade_filter_ml.config import BacktestConfig
from trade_filter_ml.evaluation.metrics import strategy_metrics, trade_metrics

REPORT_COLUMNS = (
    "trades",
    "win_rate",
    "avg_win_r",
    "avg_loss_r",
    "expectancy_r",
    "profit_factor",
    "annual_return",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "trades_per_year",
)


def baseline_metrics(
    events: pd.DataFrame,
    labels: pd.DataFrame,
    backtest: BacktestConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, float]:
    """Return trade and strategy metrics for taking every labeled event at full size."""
    ledger = build_ledger(events, labels, unfiltered_decisions(events), "unfiltered")
    daily = daily_pnl(ledger, backtest.risk_per_trade, start, end)
    return {
        **trade_metrics(ledger),
        **strategy_metrics(daily, len(ledger), backtest.periods_per_year),
    }


def to_markdown(rows: dict[tuple[str, str], dict[str, float]], title: str, note: str) -> str:
    """Render baseline rows keyed by ``(strategy, scenario)`` as a Markdown table."""
    table = pd.DataFrame.from_dict(rows, orient="index")[list(REPORT_COLUMNS)]
    table.index = pd.MultiIndex.from_tuples(table.index, names=["strategy", "scenario"])
    return f"# {title}\n\n{note}\n\n{table.to_markdown(floatfmt='.3f')}\n"
