"""Shared, causal indicator definitions used by strategies, labels and features.

Every indicator is defined once here so that, for example, the ATR that sets barrier widths is the
same ATR a feature reports. Outputs are aligned to the input index; the value at bar ``i`` uses
only bars ``<= i`` (``donchian`` uses only bars ``< i``). Recursive indicators (EMA, RSI, ATR)
depend on where the series starts, so callers mask a warm-up period before using them.
"""

import numpy as np
import pandas as pd
import talib


def _values(series: pd.Series) -> np.ndarray:
    """Return a float64 NumPy view of a series for TA-Lib."""
    return series.to_numpy(dtype=np.float64)


def sma(close: pd.Series, window: int) -> pd.Series:
    """Return the simple moving average."""
    return pd.Series(talib.SMA(_values(close), window), index=close.index)


def ema(close: pd.Series, window: int) -> pd.Series:
    """Return the EMA, alpha = 2 / (window + 1), seeded with the first SMA."""
    return pd.Series(talib.EMA(_values(close), window), index=close.index)


def rsi(close: pd.Series, window: int) -> pd.Series:
    """Return the relative strength index with Wilder smoothing, in [0, 100]."""
    return pd.Series(talib.RSI(_values(close), window), index=close.index)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    """Return the average true range with Wilder smoothing."""
    values = talib.ATR(_values(high), _values(low), _values(close), window)
    return pd.Series(values, index=close.index)


def bollinger(close: pd.Series, window: int, k: float) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return Bollinger bands ``(middle, upper, lower)``: SMA ± k population standard deviations."""
    upper, middle, lower = talib.BBANDS(_values(close), window, k, k, talib.MA_Type.SMA)  # type: ignore[attr-defined]
    index = close.index
    return (
        pd.Series(middle, index=index),
        pd.Series(upper, index=index),
        pd.Series(lower, index=index),
    )


def donchian(high: pd.Series, low: pd.Series, window: int) -> tuple[pd.Series, pd.Series]:
    """Return the prior channel ``(upper, lower)`` over the ``window`` bars before bar ``i``."""
    upper = high.rolling(window, min_periods=window).max().shift(1)
    lower = low.rolling(window, min_periods=window).min().shift(1)
    return upper, lower
