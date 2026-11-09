"""The events data contract: one row per primary signal, checked on write and read."""

import pandas as pd
import pandera.pandas as pa

from trade_filter_ml.data.schema import TIME_DTYPE

EVENT_COLUMNS = (
    "event_id",
    "strategy",
    "symbol",
    "signal_time",
    "t0",
    "side",
    "entry_price",
    "atr_at_signal",
)

EVENTS_SCHEMA = pa.DataFrameSchema(
    {
        "event_id": pa.Column(str, unique=True),
        "strategy": pa.Column(str),
        "symbol": pa.Column(str),
        "signal_time": pa.Column(TIME_DTYPE),
        "t0": pa.Column(TIME_DTYPE),
        "side": pa.Column("int8", pa.Check.isin([-1, 1])),
        "entry_price": pa.Column(float, pa.Check.gt(0)),
        "atr_at_signal": pa.Column(float, pa.Check.gt(0)),
    },
    strict=True,
    ordered=True,
    checks=pa.Check(lambda df: df["t0"] > df["signal_time"], error="t0 must follow signal_time"),
)


def validate_events_schema(events: pd.DataFrame) -> pd.DataFrame:
    """Validate ``events`` against the contract and return it unchanged."""
    return EVENTS_SCHEMA.validate(events)
