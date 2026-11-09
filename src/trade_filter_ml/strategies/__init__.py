"""Primary strategies; importing this package registers every built-in strategy."""

from trade_filter_ml.strategies import bb_rsi, donchian, ema_cross
from trade_filter_ml.strategies.base import (
    STRATEGIES,
    Strategy,
    StrategyParams,
    build_strategy,
    sided_state,
)

__all__ = [
    "STRATEGIES",
    "Strategy",
    "StrategyParams",
    "bb_rsi",
    "build_strategy",
    "donchian",
    "ema_cross",
    "sided_state",
]
