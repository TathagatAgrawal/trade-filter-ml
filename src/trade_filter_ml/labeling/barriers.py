"""Triple-barrier outcomes for signal events, from two interchangeable backends.

Both backends hold a trade from the entry bar (``t0``, filled at its open) for at most
``vertical_bars`` bars, with symmetric profit-target and stop barriers at ``± mult × ATR`` from the
entry price (ATR taken at the signal bar). ``t1`` is the close time of the bar in which the trade
exits, so a label is never treated as known before that bar has closed.

- ``reference``: walks each bar's high and low (path-aware). A bar that opens beyond a barrier
  fills at its open (gap); a bar touching both barriers resolves by ``tie_rule``.
- ``fynance``: the library's close-based triple barrier (AFML ch. 3), fed the signal-bar close as
  the reference price and ATR / price as the per-event width. It sees closes only, so it misses
  intrabar touches; the mismatch rate between backends quantifies that blind spot.

Events whose full holding window extends past the available bars are dropped, not labeled with a
truncated horizon: keeping only the ones that resolved early would bias labels toward fast exits.
"""

from typing import Literal

import numpy as np
import pandas as pd

from trade_filter_ml.config import LabelingConfig
from trade_filter_ml.data.schema import TIME_DTYPE
from trade_filter_ml.timeutils import position_of

OUTCOME_COLUMNS = ("event_id", "t1", "exit_reason", "exit_price")


def _symbol_arrays(bars: pd.DataFrame) -> dict[str, tuple[pd.DatetimeIndex, dict[str, np.ndarray]]]:
    """Return per-symbol bar times and OHLC arrays."""
    out = {}
    for symbol, group in bars.groupby("symbol", sort=True):
        group = group.sort_values("open_time")
        times = pd.DatetimeIndex(group["open_time"])
        arrays = {c: group[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close")}
        out[str(symbol)] = (times, arrays)
    return out


def _empty_outcomes() -> pd.DataFrame:
    """Return an empty outcomes frame with the right dtypes."""
    return pd.DataFrame(
        {
            "event_id": pd.Series(dtype=str),
            "t1": pd.Series(dtype=TIME_DTYPE),
            "exit_reason": pd.Series(dtype=str),
            "exit_price": pd.Series(dtype=float),
        }
    )


def reference_outcome(
    side: int,
    entry: float,
    target_width: float,
    stop_width: float,
    o: np.ndarray,
    h: np.ndarray,
    lo: np.ndarray,
    c: np.ndarray,
    tie_rule: Literal["stop_first", "target_first"],
) -> tuple[int, str, float]:
    """Resolve one trade over its holding bars; return ``(exit offset, reason, exit price)``."""
    target = entry + side * target_width
    stop = entry - side * stop_width
    for j in range(len(c)):
        # Gap through a barrier at the open: fill at the open.
        if side * (o[j] - stop) <= 0:
            return j, "sl", float(o[j])
        if side * (o[j] - target) >= 0:
            return j, "tp", float(o[j])
        hit_target = (h[j] >= target) if side == 1 else (lo[j] <= target)
        hit_stop = (lo[j] <= stop) if side == 1 else (h[j] >= stop)
        if hit_target and hit_stop:
            return (j, "sl", stop) if tie_rule == "stop_first" else (j, "tp", target)
        if hit_stop:
            return j, "sl", stop
        if hit_target:
            return j, "tp", target
    last = len(c) - 1
    return last, "vertical", float(c[last])


def reference_outcomes(
    events: pd.DataFrame, bars: pd.DataFrame, cfg: LabelingConfig, bar: pd.Timedelta
) -> pd.DataFrame:
    """Label events by walking intrabar highs and lows (path-aware reference backend)."""
    by_symbol = _symbol_arrays(bars)
    rows = []
    for event_id, symbol, t0, side, entry, atr in zip(
        events["event_id"],
        events["symbol"],
        events["t0"],
        events["side"].to_numpy(dtype=int),
        events["entry_price"].to_numpy(dtype=float),
        events["atr_at_signal"].to_numpy(dtype=float),
        strict=True,
    ):
        times, arr = by_symbol[symbol]
        start = position_of(times, t0)
        stop = start + cfg.vertical_bars
        if stop > len(times):
            continue
        window = slice(start, stop)
        offset, reason, price = reference_outcome(
            int(side),
            float(entry),
            cfg.pt_mult * float(atr),
            cfg.sl_mult * float(atr),
            arr["open"][window],
            arr["high"][window],
            arr["low"][window],
            arr["close"][window],
            cfg.tie_rule,
        )
        rows.append((event_id, times[start + offset] + bar, reason, price))
    if not rows:
        return _empty_outcomes()
    out = pd.DataFrame(rows, columns=list(OUTCOME_COLUMNS))
    out["t1"] = out["t1"].astype(TIME_DTYPE)
    return out


def fynance_outcomes(
    events: pd.DataFrame, bars: pd.DataFrame, cfg: LabelingConfig, bar: pd.Timedelta
) -> pd.DataFrame:
    """Label events with fynance's close-based triple barrier.

    ``import fynance`` imports torch, so this must not run in a process that uses LightGBM.
    """
    from fynance.features.labels import triple_barrier

    if cfg.pt_mult != cfg.sl_mult:
        raise ValueError("fynance backend scales both barriers by one vol; use pt_mult == sl_mult")
    by_symbol = _symbol_arrays(bars)
    frames = []
    for symbol, group in events.groupby("symbol", sort=True):
        times, arr = by_symbol[str(symbol)]
        close = arr["close"]
        signal_idx = times.get_indexer(pd.DatetimeIndex(group["signal_time"]))
        complete = signal_idx + cfg.vertical_bars <= len(times) - 1
        group, signal_idx = group[complete], signal_idx[complete]
        if len(group) == 0:
            continue
        vol = np.zeros(len(times))
        vol[signal_idx] = group["atr_at_signal"].to_numpy() / close[signal_idx]
        result = triple_barrier(
            close,
            events=signal_idx,
            pt=cfg.pt_mult,
            sl=cfg.sl_mult,
            max_holding=cfg.vertical_bars,
            vol=vol,
        )
        side = group["side"].to_numpy()
        touched = result["label"].astype(int)
        reason = np.where(touched == 0, "vertical", np.where(touched * side > 0, "tp", "sl"))
        exit_idx = result["t_out"]
        frames.append(
            pd.DataFrame(
                {
                    "event_id": group["event_id"].to_numpy(),
                    "t1": (times[exit_idx] + bar).astype(TIME_DTYPE),
                    "exit_reason": reason,
                    "exit_price": close[exit_idx],
                }
            )
        )
    if not frames:
        return _empty_outcomes()
    return pd.concat(frames, ignore_index=True)


def barrier_outcomes(
    events: pd.DataFrame, bars: pd.DataFrame, cfg: LabelingConfig, bar: pd.Timedelta
) -> pd.DataFrame:
    """Return exit time, reason and price per event using the configured backend."""
    backend = reference_outcomes if cfg.backend == "reference" else fynance_outcomes
    return backend(events, bars, cfg, bar)
