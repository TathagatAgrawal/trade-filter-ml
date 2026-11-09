"""Retrain dates and the purged calibration slice for walk-forward training."""

import numpy as np
import pandas as pd

from trade_filter_ml.timeutils import utc


def retrain_dates(
    signal_time: pd.Series, freq: str, first: pd.Timestamp | None = None
) -> list[pd.Timestamp]:
    """Return calendar retrain dates from ``first`` (default: one year in) past the last signal."""
    times = pd.DatetimeIndex(signal_time)
    if len(times) == 0:
        return []
    begin = utc(first) if first is not None else times.min() + pd.DateOffset(years=1)
    end = times.max() + pd.tseries.frequencies.to_offset(freq)
    return list(pd.date_range(begin.normalize(), end, freq=freq, normalize=True))


def calibration_split(
    signal_time: pd.Series,
    t1: pd.Series,
    train: np.ndarray,
    fraction: float,
    embargo: pd.Timedelta,
) -> tuple[np.ndarray, np.ndarray]:
    """Split training rows into a fitting set and the most recent ``fraction`` for calibration.

    The calibration slice starts at the ``1 - fraction`` time quantile of the training rows'
    signal times; fitting rows must have exited ``embargo`` before it starts, so no fitting label
    overlaps a calibration label.
    """
    if len(train) == 0 or fraction <= 0:
        return train, np.empty(0, dtype=train.dtype)
    times = pd.DatetimeIndex(signal_time.iloc[train])
    cut = times.sort_values()[int(np.floor((1 - fraction) * (len(times) - 1)))]
    calibration = train[times >= cut]
    exits = pd.DatetimeIndex(t1.iloc[train])
    fit = train[exits < cut - embargo]
    return fit, calibration
