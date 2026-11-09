"""Trade- and strategy-level metrics computed from a trade ledger and its daily P&L.

Model-level metrics (AUC, log loss, calibration) are added with the modeling phases.
"""

import numpy as np
import pandas as pd

from trade_filter_ml.backtest.ledger import equity_curve, max_drawdown


def trade_metrics(ledger: pd.DataFrame, n_signals: int | None = None) -> dict[str, float]:
    """Return trade count, win rate, average win/loss and expectancy in R, and profit factor."""
    r = ledger["r_multiple"].to_numpy() * ledger["size"].to_numpy()
    wins, losses = r[r > 0], r[r <= 0]
    gross_loss = -losses.sum()
    metrics = {
        "trades": float(len(r)),
        "win_rate": float(np.mean(r > 0)) if len(r) else float("nan"),
        "avg_win_r": float(wins.mean()) if len(wins) else float("nan"),
        "avg_loss_r": float(losses.mean()) if len(losses) else float("nan"),
        "expectancy_r": float(r.mean()) if len(r) else float("nan"),
        "profit_factor": float(wins.sum() / gross_loss) if gross_loss > 0 else float("inf"),
    }
    if n_signals:
        metrics["coverage"] = len(r) / n_signals
    return metrics


def strategy_metrics(daily: pd.Series, n_trades: int, periods_per_year: int) -> dict[str, float]:
    """Return return, volatility, Sharpe, Sortino, drawdown, Calmar and turnover from daily P&L."""
    values = daily.to_numpy()
    years = len(values) / periods_per_year
    mean, std = values.mean(), values.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(values, 0.0) ** 2))
    annual_return = mean * periods_per_year
    drawdown = max_drawdown(equity_curve(daily))
    return {
        "total_return": float(values.sum()),
        "annual_return": float(annual_return),
        "annual_vol": float(std * np.sqrt(periods_per_year)),
        "sharpe": float(mean / std * np.sqrt(periods_per_year)) if std > 0 else float("nan"),
        "sortino": (
            float(mean / downside * np.sqrt(periods_per_year)) if downside > 0 else float("nan")
        ),
        "max_drawdown": drawdown,
        "calmar": float(annual_return / drawdown) if drawdown > 0 else float("nan"),
        "trades_per_year": float(n_trades / years) if years > 0 else float("nan"),
    }
