"""EMA crossover (momentum): long while the fast EMA is above the slow EMA, short while below.

The state is the side of the fast EMA relative to the slow one; with the default ``edge`` firing
policy an event is emitted exactly on the bar where the fast EMA crosses the slow one.
"""

import pandas as pd

from trade_filter_ml import indicators
from trade_filter_ml.strategies.base import STRATEGIES, Strategy, StrategyParams, sided_state

# An EMA keeps a decaying memory of its SMA seed; after this many slow windows it is settled.
EMA_SETTLE_WINDOWS = 4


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
