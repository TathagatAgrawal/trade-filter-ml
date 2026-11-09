"""Independent cross-check: replay sampled trades through vectorbt's stop-loss/take-profit engine.

Each sampled event becomes one column: the signal bar followed by its ``vertical_bars`` holding
bars. vectorbt never checks stops on the bar an order fills in, so the order is placed on the signal
bar at the event's entry price (the next bar's open, which a 24/7 market prints at the signal
close); stops are then measured from that fill and checked on every holding bar, and the position is
force-closed at the last bar's close (vectorbt has no time-based stop). vectorbt checks stops
against bar highs and lows without the intrabar path, so ties follow its own convention; comparing
its gross outcomes with our labels gives the mismatch rate the brief asks to report.
"""

import numpy as np
import pandas as pd

from trade_filter_ml.config import LabelingConfig
from trade_filter_ml.timeutils import position_of


def _windows(
    events: pd.DataFrame, bars: pd.DataFrame, length: int
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Return the events that have a full window and their OHLC windows, shape (length, n)."""
    kept: list[int] = []
    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("open", "high", "low", "close")}
    for symbol, group in bars.groupby("symbol", sort=True):
        group = group.sort_values("open_time")
        times = pd.DatetimeIndex(group["open_time"])
        arrays = {k: group[k].to_numpy(dtype=float) for k in cols}
        mine = events[events["symbol"] == symbol]
        for row, t0 in zip(mine.index, pd.DatetimeIndex(mine["t0"]), strict=True):
            start = position_of(times, t0) - 1  # the signal bar
            if start < 0 or start + length > len(times):
                continue
            kept.append(row)
            for k in cols:
                cols[k].append(arrays[k][start : start + length])
    stacked = {k: np.column_stack(v) if v else np.empty((length, 0)) for k, v in cols.items()}
    return events.loc[kept].reset_index(drop=True), stacked


def vectorbt_outcomes(
    events: pd.DataFrame, bars: pd.DataFrame, cfg: LabelingConfig
) -> pd.DataFrame:
    """Return per-event gross return and exit offset as simulated by vectorbt (no costs)."""
    import vectorbt as vbt
    from vectorbt.portfolio.enums import StopEntryPrice

    length = cfg.vertical_bars + 1
    sample, ohlc = _windows(events, bars, length)
    n = len(sample)
    if n == 0:
        return pd.DataFrame(columns=["event_id", "vbt_return", "vbt_exit_offset"])
    first = np.zeros((length, n), dtype=bool)
    first[0] = True
    last = np.zeros((length, n), dtype=bool)
    last[-1] = True
    long = (sample["side"] == 1).to_numpy()
    entry = sample["entry_price"].to_numpy()
    price = np.where(first, entry, ohlc["close"])
    atr_frac = (sample["atr_at_signal"] / sample["entry_price"]).to_numpy()
    pf = vbt.Portfolio.from_signals(
        close=ohlc["close"],
        open=ohlc["open"],
        high=ohlc["high"],
        low=ohlc["low"],
        entries=first & long,
        exits=last & long,
        short_entries=first & ~long,
        short_exits=last & ~long,
        price=price,
        # Full 2-D arrays: vectorbt broadcasts 1-D inputs along rows, not columns.
        sl_stop=np.broadcast_to(cfg.sl_mult * atr_frac, (length, n)),
        tp_stop=np.broadcast_to(cfg.pt_mult * atr_frac, (length, n)),
        stop_entry_price=StopEntryPrice.FillPrice,
        fees=0.0,
        slippage=0.0,
        freq="1h",
    )
    trades = pf.trades.records
    by_col = (
        pd.DataFrame(
            {"col": trades["col"], "ret": trades["return"], "exit_idx": trades["exit_idx"]}
        )
        .groupby("col")
        .first()
    )
    return pd.DataFrame(
        {
            "event_id": sample["event_id"].to_numpy(),
            "vbt_return": by_col["ret"].reindex(range(n)).to_numpy(),
            # Offset from the entry bar t0 (row 1), comparable with the labels' exit bar.
            "vbt_exit_offset": by_col["exit_idx"].reindex(range(n)).to_numpy() - 1,
        }
    )


def cross_check(
    events: pd.DataFrame,
    bars: pd.DataFrame,
    labels: pd.DataFrame,
    cfg: LabelingConfig,
    *,
    sample_size: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Compare vectorbt's gross outcomes with ``labels`` on a random sample of events."""
    labeled = events[events["event_id"].isin(labels["event_id"])]
    sample = labeled.sample(n=min(sample_size, len(labeled)), random_state=seed)
    vbt_out = vectorbt_outcomes(sample, bars, cfg)
    joined = vbt_out.merge(labels[["event_id", "gross_return"]], on="event_id")
    sign_differs = np.sign(joined["vbt_return"]) != np.sign(joined["gross_return"])
    return {
        "n": float(len(joined)),
        "gross_sign_differs": float(sign_differs.mean()),
        "median_abs_return_gap": float(
            (joined["vbt_return"] - joined["gross_return"]).abs().median()
        ),
    }
