"""Generic look-ahead test: changing the future must not change anything computed for the past.

For every indicator, every registered strategy and the event builder, compute outputs, perturb
all bars strictly after a cut-off, recompute, and require identical outputs up to the cut-off.
New strategies are covered automatically once registered.
"""

import numpy as np
import pandas as pd
import pytest

from trade_filter_ml import indicators
from trade_filter_ml.config import StrategyConfig
from trade_filter_ml.events.build import build_events
from trade_filter_ml.strategies import STRATEGIES
from trade_filter_ml.synthetic import SyntheticConfig, generate

CUT = 1500


@pytest.fixture(scope="module")
def bars_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one symbol's bars and a copy whose bars after ``CUT`` are randomly rescaled."""
    bars = generate(SyntheticConfig(n_bars=2500, symbols=("AUSDT",))).bars
    perturbed = bars.copy()
    rng = np.random.default_rng(0)
    factor = np.exp(rng.normal(0, 0.05, len(bars) - CUT - 1))
    for col in ("open", "high", "low", "close"):
        perturbed.loc[CUT + 1 :, col] = perturbed.loc[CUT + 1 :, col].to_numpy() * factor
    perturbed.loc[CUT + 1 :, "volume"] = perturbed.loc[CUT + 1 :, "volume"].to_numpy() * 3
    return bars, perturbed


INDICATORS = {
    "sma": lambda b: indicators.sma(b["close"], 20),
    "ema": lambda b: indicators.ema(b["close"], 20),
    "rsi": lambda b: indicators.rsi(b["close"], 14),
    "atr": lambda b: indicators.atr(b["high"], b["low"], b["close"], 14),
    "bollinger_lower": lambda b: indicators.bollinger(b["close"], 20, 2.0)[2],
    "donchian_upper": lambda b: indicators.donchian(b["high"], b["low"], 55)[0],
}


@pytest.mark.parametrize("name", list(INDICATORS))
def test_indicators_are_causal(name: str, bars_pair: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Indicator values up to the cut-off ignore later bars."""
    original, perturbed = (INDICATORS[name](b).iloc[: CUT + 1] for b in bars_pair)
    pd.testing.assert_series_equal(original, perturbed)


@pytest.mark.parametrize("name", STRATEGIES.names())
def test_strategies_are_causal(name: str, bars_pair: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Strategy states up to the cut-off ignore later bars."""
    strategy = STRATEGIES.get(name)()
    original, perturbed = (strategy.signal_state(b).iloc[: CUT + 1] for b in bars_pair)
    pd.testing.assert_series_equal(original, perturbed)
    assert (original != 0).any(), "strategy never fired; the test would be vacuous"


@pytest.mark.parametrize("name", STRATEGIES.names())
def test_events_are_causal(name: str, bars_pair: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Events signaled before the cut-off are identical, including entry fills before it."""
    cfg = StrategyConfig(name=name)
    start, end = pd.Timestamp("2000-01-01", tz="UTC"), pd.Timestamp("2100-01-01", tz="UTC")
    cut_time = bars_pair[0]["open_time"].iloc[CUT]
    built = [
        build_events(b, cfg, atr_window=14, bar=pd.Timedelta(hours=1), start=start, end=end)
        for b in bars_pair
    ]
    original, perturbed = (e[e["t0"] <= cut_time].reset_index(drop=True) for e in built)
    pd.testing.assert_frame_equal(original, perturbed)
    assert len(original) > 0
