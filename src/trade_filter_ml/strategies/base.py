"""Base class and registry for deterministic primary strategies.

A strategy maps one symbol's bars to a *signal state* per bar: +1 when its long condition holds
at that bar's close, -1 for the short condition, 0 otherwise. Turning states into events (on
every bar, or only when the state turns on or flips) is the events module's job, governed by the
strategy config's ``fire_on`` policy, so every strategy shares one firing implementation.
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from trade_filter_ml.config import StrategyConfig
from trade_filter_ml.config.schemas import FrozenModel
from trade_filter_ml.registry import Registry


class StrategyParams(FrozenModel):
    """Base for each strategy's fixed parameters; defaults are the brief's textbook values."""


class Strategy(ABC):
    """A deterministic rule producing sided signal states from one symbol's bars."""

    name: ClassVar[str]
    params_model: ClassVar[type[StrategyParams]]

    def __init__(self, params: StrategyParams | dict[str, Any] | None = None) -> None:
        """Validate and store parameters (a dict is validated against ``params_model``)."""
        if isinstance(params, StrategyParams):
            if not isinstance(params, self.params_model):
                raise TypeError(f"{self.name} expects {self.params_model.__name__}")
            self.params = params
        else:
            self.params = self.params_model.model_validate(params or {})

    @property
    @abstractmethod
    def warmup_bars(self) -> int:
        """Number of leading bars whose indicators are unreliable and must not fire signals."""

    @abstractmethod
    def compute_state(self, bars: pd.DataFrame) -> pd.Series:
        """Return the raw state (+1/-1/0, NaN-free) for each bar of one symbol."""

    def signal_state(self, bars: pd.DataFrame) -> pd.Series:
        """Return the validated signal state as int8 aligned to ``bars.index``."""
        state = self.compute_state(bars)
        if not state.index.equals(bars.index):
            raise ValueError(f"{self.name}: state index does not match bars index")
        values = state.to_numpy()
        if not np.isin(values, (-1, 0, 1)).all():
            raise ValueError(f"{self.name}: state values must be in {{-1, 0, 1}}")
        return state.astype(np.int8)

    def signal_features(
        self, bars: pd.DataFrame, positions: np.ndarray, sides: np.ndarray
    ) -> pd.DataFrame:
        """Return scale-free trigger-strength features, one row per position; none by default.

        ``positions`` index into ``bars`` (one symbol, sorted); ``sides`` are the event sides, so
        features can be oriented to read "how strong was the trigger in the trade's direction".
        """
        return pd.DataFrame(index=range(len(positions)))

    def __repr__(self) -> str:
        """Show the strategy name and parameters."""
        return f"{type(self).__name__}({self.params.model_dump()})"


STRATEGIES: Registry[type[Strategy]] = Registry("strategy")


def sided_state(long: pd.Series, short: pd.Series) -> pd.Series:
    """Combine boolean long/short conditions into a +1/-1/0 state (NaN comparisons are False)."""
    if (long & short).any():
        raise ValueError("long and short conditions overlap")
    return long.astype(np.int8) - short.astype(np.int8)


def build_strategy(cfg: StrategyConfig) -> Strategy:
    """Instantiate the registered strategy named in ``cfg`` with its parameters."""
    return STRATEGIES.get(cfg.name)(cfg.params)
