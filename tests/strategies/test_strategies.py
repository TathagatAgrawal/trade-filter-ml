"""Strategy rules checked on small hand-built series."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from tests.helpers import make_bars
from trade_filter_ml import indicators
from trade_filter_ml.config import load_strategy_configs
from trade_filter_ml.strategies import STRATEGIES, build_strategy
from trade_filter_ml.strategies.bb_rsi import BollingerRsiFade
from trade_filter_ml.strategies.donchian import DonchianBreakout
from trade_filter_ml.strategies.ema_cross import EmaCrossover

# Highs/lows from make_bars(spread=1): high = max(open, close) + 1, low = min(open, close) - 1.
DONCHIAN_CLOSES = [10, 10, 10, 10, 12, 12, 8, 10, 10, 10, 6, 4, 4]
# Worked by hand with window=3 (prior 3 bars):
#   bar 4: close 12 > prior high 11 -> long
#   bar 6: close 8 < prior low 9 (bars 3-5) -> short
#   bar 10: close 6 < prior low 7 (bars 7-9) -> short
#   bar 11: close 4 < prior low 5 (bars 8-10) -> still short
#   bar 12: close 4 > prior low 3 (bars 9-11) -> flat
DONCHIAN_STATE = [0, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, -1, 0]

# Alternating 100/101, a drop to 95 at bar 40, alternation again, a pump to 106 at bar 50.
BB_CLOSES = [100.0, 101.0] * 20 + [95.0] + [100.0, 101.0] * 4 + [100.0, 106.0]


def test_registry_holds_the_three_brief_strategies() -> None:
    """All strategies from the brief are registered under their config names."""
    assert set(STRATEGIES.names()) >= {"donchian", "bb_rsi", "ema_cross"}


def test_shipped_configs_build_with_textbook_defaults() -> None:
    """Each shipped config builds its strategy with the brief's fixed parameters."""
    built = {name: build_strategy(cfg) for name, cfg in load_strategy_configs().items()}
    assert built["donchian"].params.model_dump() == {"window": 55}
    assert built["bb_rsi"].params.model_dump() == {
        "bb_window": 20,
        "bb_k": 2.0,
        "rsi_window": 14,
        "rsi_low": 30.0,
        "rsi_high": 70.0,
    }
    assert built["ema_cross"].params.model_dump() == {"fast": 20, "slow": 50}


def test_unknown_parameter_is_rejected() -> None:
    """Typos in strategy parameters fail at construction."""
    with pytest.raises(ValidationError):
        DonchianBreakout({"windw": 55})


def test_donchian_hand_checked_series() -> None:
    """Donchian(3) states match the hand-worked series above."""
    bars = make_bars(DONCHIAN_CLOSES)
    assert list(DonchianBreakout({"window": 3}).signal_state(bars)) == DONCHIAN_STATE


def test_bb_rsi_hand_checked_series() -> None:
    """The drop fires long and the pump fires short; nothing else fires.

    Bar 40: window of five 101s, four 100s and a 95 has mean 100 and population std sqrt(3), so
    the lower band is 100 - 2*sqrt(3) = 96.536 and 95 is below it, with RSI(3) at 15 (< 30).
    Bar 50: mirrored window, mean 101, upper band 101 + 2*sqrt(3) = 104.464 < 106, RSI 84.5.
    """
    bars = make_bars(BB_CLOSES)
    strategy = BollingerRsiFade({"bb_window": 10, "rsi_window": 3})
    state = strategy.signal_state(bars)
    _, upper, lower = indicators.bollinger(bars["close"], 10, 2.0)
    assert lower.iloc[40] == pytest.approx(100 - 2 * np.sqrt(3))
    assert upper.iloc[50] == pytest.approx(101 + 2 * np.sqrt(3))
    assert {i: int(s) for i, s in state.items() if s != 0} == {40: 1, 50: -1}


def test_bb_rsi_needs_both_conditions() -> None:
    """A band break without an extreme RSI does not fire."""
    bars = make_bars(BB_CLOSES)
    strategy = BollingerRsiFade({"bb_window": 10, "rsi_window": 3, "rsi_low": 10.0})
    assert strategy.signal_state(bars).iloc[40] == 0


def test_ema_cross_state_flips_exactly_at_the_crossing() -> None:
    """The state turns long on the first bar where EMA(fast) exceeds EMA(slow)."""
    closes = list(np.linspace(120, 100, 30)) + list(np.linspace(100.5, 115, 20))
    bars = make_bars(closes)
    strategy = EmaCrossover({"fast": 3, "slow": 6})
    state = strategy.signal_state(bars).to_numpy()
    fast = indicators.ema(bars["close"], 3).to_numpy()
    slow = indicators.ema(bars["close"], 6).to_numpy()
    turned_long = np.flatnonzero((state[1:] == 1) & (state[:-1] == -1)) + 1
    assert len(turned_long) == 1
    i = turned_long[0]
    assert fast[i - 1] < slow[i - 1] and fast[i] > slow[i]
    assert i > 30  # after the price trough at bar 29


@pytest.mark.parametrize("name", ["donchian", "bb_rsi", "ema_cross"])
def test_state_is_flat_on_constant_prices(name: str) -> None:
    """No strategy fires on a perfectly flat market."""
    bars = make_bars([100.0] * 400)
    state = STRATEGIES.get(name)().signal_state(bars)
    assert (state == 0).all()


def test_state_must_align_with_bars() -> None:
    """A strategy returning a misaligned state is rejected."""

    class Broken(DonchianBreakout):
        """Returns a state with the wrong index."""

        def compute_state(self, bars: pd.DataFrame) -> pd.Series:
            """Return a shifted index to trigger the alignment check."""
            return pd.Series(0, index=bars.index + 1)

    with pytest.raises(ValueError, match="index"):
        Broken().signal_state(make_bars([1.0, 2.0]))
