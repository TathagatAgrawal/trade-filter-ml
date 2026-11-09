"""Donchian breakout (trend): long above the prior N-bar high, short below the prior N-bar low."""

import numpy as np
import pandas as pd

from trade_filter_ml import indicators
from trade_filter_ml.strategies.base import STRATEGIES, Strategy, StrategyParams, sided_state

ATR_WINDOW = 14  # normalizer for signal features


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

    def signal_features(
        self, bars: pd.DataFrame, positions: np.ndarray, sides: np.ndarray
    ) -> pd.DataFrame:
        """Return breakout distance past the channel edge and channel width, in ATR units."""
        upper, lower = indicators.donchian(bars["high"], bars["low"], self.params.window)
        atr = indicators.atr(bars["high"], bars["low"], bars["close"], ATR_WINDOW).to_numpy()
        close = bars["close"].to_numpy()[positions]
        up, lo, a = upper.to_numpy()[positions], lower.to_numpy()[positions], atr[positions]
        edge = np.where(sides == 1, up, lo)
        return pd.DataFrame(
            {
                "breakout_atr": sides * (close - edge) / a,
                "channel_width_atr": (up - lo) / a,
            }
        )
