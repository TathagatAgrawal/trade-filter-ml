"""Indicator values checked against hand calculations on tiny series."""

import numpy as np
import pandas as pd
import pytest

from trade_filter_ml import indicators


def series(values: list[float]) -> pd.Series:
    """Return a float series with a default index."""
    return pd.Series(values, dtype=float)


def test_sma_and_ema_seeded_by_sma() -> None:
    """SMA(3) of 1..5 is 2,3,4; EMA(3) starts at that SMA and moves halfway (alpha=0.5)."""
    x = series([1, 2, 3, 4, 5])
    np.testing.assert_allclose(indicators.sma(x, 3), [np.nan, np.nan, 2, 3, 4])
    # EMA: seed 2; 2 + 0.5 * (4 - 2) = 3; 3 + 0.5 * (5 - 3) = 4.
    np.testing.assert_allclose(indicators.ema(x, 3), [np.nan, np.nan, 2, 3, 4])


def test_rsi_wilder() -> None:
    """RSI(2) of 1,2,3,2: all gains -> 100; then avg gain 0.5, avg loss 0.5 -> 50."""
    np.testing.assert_allclose(indicators.rsi(series([1, 2, 3, 2]), 2), [np.nan, np.nan, 100, 50])


def test_atr_wilder_true_range() -> None:
    """ATR(2): TR = 2.5, 2, 3; first ATR = mean(2.5, 2) = 2.25; then (2.25 + 3) / 2 = 2.625."""
    high, low = series([10, 12, 11, 13]), series([9, 10, 9, 11])
    close = series([9.5, 11, 10, 12])
    np.testing.assert_allclose(indicators.atr(high, low, close, 2), [np.nan, np.nan, 2.25, 2.625])


def test_bollinger_uses_population_std() -> None:
    """Bands of 1..5 with k=2: mean 3 ± 2 * sqrt(2) (population std of 1..5 is sqrt(2))."""
    mid, upper, lower = indicators.bollinger(series([1, 2, 3, 4, 5]), 5, 2.0)
    assert mid.iloc[-1] == pytest.approx(3.0)
    assert upper.iloc[-1] == pytest.approx(3 + 2 * np.sqrt(2))
    assert lower.iloc[-1] == pytest.approx(3 - 2 * np.sqrt(2))


def test_donchian_excludes_current_bar() -> None:
    """The channel at bar i covers bars i-window .. i-1 only."""
    high = series([1, 5, 2, 3, 9])
    low = series([0, 4, 1, 2, 8])
    upper, lower = indicators.donchian(high, low, 3)
    np.testing.assert_allclose(upper, [np.nan, np.nan, np.nan, 5, 5])
    np.testing.assert_allclose(lower, [np.nan, np.nan, np.nan, 0, 1])
