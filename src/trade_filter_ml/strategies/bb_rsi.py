"""Bollinger + RSI fade (mean reversion): buy oversold breaks of the lower band, sell the mirror."""

import pandas as pd

from trade_filter_ml import indicators
from trade_filter_ml.strategies.base import STRATEGIES, Strategy, StrategyParams, sided_state

# Wilder-smoothed RSI keeps a decaying memory of its start; after this many windows it is settled.
RSI_SETTLE_WINDOWS = 10


class BollingerRsiParams(StrategyParams):
    """Band length and width, RSI length, and oversold/overbought thresholds."""

    bb_window: int = 20
    bb_k: float = 2.0
    rsi_window: int = 14
    rsi_low: float = 30.0
    rsi_high: float = 70.0


@STRATEGIES.register("bb_rsi")
class BollingerRsiFade(Strategy):
    """Long when close < lower band and RSI < low; short when close > upper band and RSI > high."""

    name = "bb_rsi"
    params_model = BollingerRsiParams
    params: BollingerRsiParams

    @property
    def warmup_bars(self) -> int:
        """Bands need ``bb_window`` bars; RSI needs several windows to forget its seed."""
        return max(self.params.bb_window, RSI_SETTLE_WINDOWS * self.params.rsi_window)

    def compute_state(self, bars: pd.DataFrame) -> pd.Series:
        """Return +1 for oversold band breaks, -1 for overbought band breaks."""
        p = self.params
        close = bars["close"]
        _, upper, lower = indicators.bollinger(close, p.bb_window, p.bb_k)
        rsi = indicators.rsi(close, p.rsi_window)
        return sided_state(
            (close < lower) & (rsi < p.rsi_low),
            (close > upper) & (rsi > p.rsi_high),
        )
