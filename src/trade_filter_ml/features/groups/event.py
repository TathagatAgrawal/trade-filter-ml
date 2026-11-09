"""Per-event feature groups: trigger strength, strategy state, calendar and side."""

import numpy as np
import pandas as pd

from trade_filter_ml.features.base import FEATURE_GROUPS, FeatureContext, FeatureGroup, GroupParams


def _indexed(events: pd.DataFrame, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    """Return ``columns`` as a frame indexed by the events' ids."""
    return pd.DataFrame(columns, index=pd.Index(events["event_id"].to_numpy(), name="event_id"))


@FEATURE_GROUPS.register("signal")
class Signal(FeatureGroup):
    """Strength of the trigger itself (strategy-specific) and bars since the previous signal."""

    name = "signal"

    def compute(self, ctx: FeatureContext) -> pd.DataFrame:
        """Return each strategy's trigger features plus log bars since its previous signal."""
        parts = []
        for (strategy_name, symbol), events in ctx.events.groupby(
            ["strategy", "symbol"], sort=True
        ):
            bars = ctx.symbol_bars(str(symbol))
            positions = ctx.signal_positions(bars, events["signal_time"])
            strategy = ctx.strategies[str(strategy_name)]
            trigger = strategy.signal_features(bars, positions, events["side"].to_numpy())
            trigger.index = pd.Index(events["event_id"].to_numpy(), name="event_id")
            unshifted = positions + ctx.shift_bars
            gaps = np.diff(unshifted, prepend=np.nan)
            trigger["log_bars_since_signal"] = np.log(gaps)
            parts.append(trigger)
        return pd.concat(parts)


@FEATURE_GROUPS.register("strategy_state")
class StrategyState(FeatureGroup):
    """Recent performance of the same strategy: win rate and mean R of its last resolved trades."""

    name = "strategy_state"
    requires_labels = True

    class Params(GroupParams):
        """Look-back lengths in trades."""

        lookbacks: tuple[int, ...] = (20, 50)

    params_model = Params
    params: Params

    def compute(self, ctx: FeatureContext) -> pd.DataFrame:
        """Return win rate and mean R over the last N trades that exited before the signal bar."""
        parts = []
        for strategy_name, events in ctx.events.groupby("strategy", sort=True):
            columns: dict[str, np.ndarray] = {}
            for n in self.params.lookbacks:
                win_rate, mean_r = ctx.resolved.last_n_stats(
                    str(strategy_name), events["signal_time"], n
                )
                columns[f"win_rate_{n}"] = win_rate
                columns[f"mean_r_{n}"] = mean_r
            parts.append(_indexed(events, columns))
        return pd.concat(parts)


@FEATURE_GROUPS.register("calendar")
class Calendar(FeatureGroup):
    """Hour of day and day of week at the decision time, cyclically encoded."""

    name = "calendar"

    def compute(self, ctx: FeatureContext) -> pd.DataFrame:
        """Return sin/cos of hour and weekday at the signal bar's close."""
        decided = pd.DatetimeIndex(ctx.events["signal_time"]) + ctx.bar
        hour = 2 * np.pi * decided.hour.to_numpy() / 24
        day = 2 * np.pi * decided.day_of_week.to_numpy() / 7
        return _indexed(
            ctx.events,
            {
                "hour_sin": np.sin(hour),
                "hour_cos": np.cos(hour),
                "dow_sin": np.sin(day),
                "dow_cos": np.cos(day),
            },
        )


@FEATURE_GROUPS.register("side")
class Side(FeatureGroup):
    """The trade direction chosen by the strategy (+1 long, -1 short)."""

    name = "side"

    def compute(self, ctx: FeatureContext) -> pd.DataFrame:
        """Return the event side as a float feature."""
        return _indexed(ctx.events, {"side": ctx.events["side"].to_numpy(dtype=float)})
