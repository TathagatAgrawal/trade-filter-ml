"""Donchian breakout (trend): long above the prior N-bar high, short below the prior N-bar low."""

import pandas as pd

from trade_filter_ml import indicators
from trade_filter_ml.strategies.base import STRATEGIES, Strategy, StrategyParams, sided_state


class DonchianParams(StrategyParams):
    """Channel length in bars."""

    window: int = 55


@STRATEGIES.register("donchian")
class DonchianBreakout(Strategy):
    """Long when the close exceeds the prior ``window``-bar high; short below the prior low."""

    name = "donchian"
    params_model = DonchianParams
    params: DonchianParams

    @property
    def warmup_bars(self) -> int:
        """The channel needs ``window`` prior bars."""
        return self.params.window

    def compute_state(self, bars: pd.DataFrame) -> pd.Series:
        """Return +1 above the prior channel high, -1 below the prior channel low."""
        upper, lower = indicators.donchian(bars["high"], bars["low"], self.params.window)
        return sided_state(bars["close"] > upper, bars["close"] < lower)
