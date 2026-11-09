"""Trade- and strategy-level metrics computed from a trade ledger and its daily P&L.

Model-level metrics (AUC, log loss, calibration) are added with the modeling phases.
"""

import numpy as np
import pandas as pd

from trade_filter_ml.backtest.ledger import equity_curve, max_drawdown


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Return the weighted mean, or NaN when the weights sum to zero."""
    total = weights.sum()
    return float((values * weights).sum() / total) if total > 0 else float("nan")


def trade_metrics(ledger: pd.DataFrame, n_signals: int | None = None) -> dict[str, float]:
    """Return trade count, win rate, average win/loss and expectancy in R, and profit factor.

    Everything is per unit of risk taken: each trade counts in proportion to its ``size``, so
    scaling every position by the same factor leaves the metrics unchanged (an unweighted mean of
    ``size × R`` would drift toward zero as sizes shrink and look like skill).
    """
    r = ledger["r_multiple"].to_numpy(dtype=float)
    size = ledger["size"].to_numpy(dtype=float)
    win = r > 0
    gross_win = (r * size)[win].sum()
    gross_loss = -(r * size)[~win].sum()
    metrics = {
        "trades": float(len(r)),
        "win_rate": _weighted_mean(win.astype(float), size),
        "avg_win_r": _weighted_mean(r[win], size[win]),
        "avg_loss_r": _weighted_mean(r[~win], size[~win]),
        "expectancy_r": _weighted_mean(r, size),
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else float("inf"),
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


def expected_calibration_error(
    y: np.ndarray, proba: np.ndarray, weight: np.ndarray, n_bins: int = 10
) -> float:
    """Return the weighted mean gap between predicted and observed rates over equal-width bins."""
    bins = np.clip((np.asarray(proba) * n_bins).astype(int), 0, n_bins - 1)
    total = weight.sum()
    error = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            w = weight[in_bin]
            gap = np.average(proba[in_bin], weights=w) - np.average(y[in_bin], weights=w)
            error += w.sum() / total * abs(gap)
    return float(error)


def model_metrics(
    y: np.ndarray, proba: np.ndarray, weight: np.ndarray, coverage: float = 0.5
) -> dict[str, float]:
    """Return AUC, PR-AUC, log loss, Brier, calibration error and precision at fixed coverage."""
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

    from trade_filter_ml.tuning.search import precision_at_coverage

    y, proba, weight = (
        np.asarray(y),
        np.asarray(proba, dtype=float),
        np.asarray(weight, dtype=float),
    )
    two_classes = len(np.unique(y)) == 2
    clipped = np.clip(proba, 1e-7, 1 - 1e-7)
    return {
        "auc": float(roc_auc_score(y, proba, sample_weight=weight)) if two_classes else np.nan,
        "pr_auc": (
            float(average_precision_score(y, proba, sample_weight=weight))
            if two_classes
            else np.nan
        ),
        "log_loss": float(log_loss(y, clipped, sample_weight=weight, labels=[0, 1])),
        "brier": float(brier_score_loss(y, proba, sample_weight=weight)),
        "ece": expected_calibration_error(y, proba, weight),
        "precision_at_coverage": precision_at_coverage(y, proba, weight, coverage),
        "base_rate": float(np.average(y, weights=weight)),
    }
