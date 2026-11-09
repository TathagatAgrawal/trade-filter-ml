"""EMA crossover (momentum): long while the fast EMA is above the slow EMA, short while below.

The state is the side of the fast EMA relative to the slow one; with the default ``edge`` firing
policy an event is emitted exactly on the bar where the fast EMA crosses the slow one.
"""

import numpy as np
import pandas as pd

from trade_filter_ml import indicators
from trade_filter_ml.strategies.base import STRATEGIES, Strategy, StrategyParams, sided_state

# An EMA keeps a decaying memory of its SMA seed; after this many slow windows it is settled.
EMA_SETTLE_WINDOWS = 4
ATR_WINDOW = 14  # normalizer for signal features
SLOPE_BARS = 5


class EmaCrossParams(StrategyParams):
    """Fast and slow EMA lengths."""

    fast: int = 20
    slow: int = 50


@STRATEGIES.register("ema_cross")
class EmaCrossover(Strategy):
    """+1 while EMA(fast) > EMA(slow), -1 while below; crossings are the signal events."""

    name = "ema_cross"
    params_model = EmaCrossParams
    params: EmaCrossParams

    @property
    def warmup_bars(self) -> int:
        """The slow EMA needs several windows to forget its seed."""
        return EMA_SETTLE_WINDOWS * self.params.slow

    def compute_state(self, bars: pd.DataFrame) -> pd.Series:
        """Return the side of the fast EMA relative to the slow EMA."""
        fast = indicators.ema(bars["close"], self.params.fast)
        slow = indicators.ema(bars["close"], self.params.slow)
        return sided_state(fast > slow, fast < slow)

    def signal_features(
        self, bars: pd.DataFrame, positions: np.ndarray, sides: np.ndarray
    ) -> pd.DataFrame:
        """Return the EMA spread and the slow EMA's recent slope, in ATR units, side-oriented."""
        close = bars["close"]
        fast = indicators.ema(close, self.params.fast).to_numpy()
        slow = indicators.ema(close, self.params.slow).to_numpy()
        atr = indicators.atr(bars["high"], bars["low"], close, ATR_WINDOW).to_numpy()
        prior = np.clip(positions - SLOPE_BARS, 0, None)
        a = atr[positions]
        return pd.DataFrame(
            {
                "ema_spread_atr": sides * (fast[positions] - slow[positions]) / a,
                "slow_slope_atr": sides * (slow[positions] - slow[prior]) / a,
            }
        )
