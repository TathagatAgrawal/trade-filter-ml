"""The bars data contract: column names, dtypes and the pandera schema checked on write and read."""

import pandas as pd
import pandera.pandas as pa

TIME_DTYPE = pd.DatetimeTZDtype("us", "UTC")

PRICE_COLUMNS = ("open", "high", "low", "close")
VOLUME_COLUMNS = ("volume", "quote_volume", "taker_buy_base", "taker_buy_quote")
BAR_COLUMNS = (
    "symbol",
    "open_time",
    *PRICE_COLUMNS,
    *VOLUME_COLUMNS,
    "n_trades",
    "is_filled",
)

BARS_SCHEMA = pa.DataFrameSchema(
    {
        "symbol": pa.Column(str),
        "open_time": pa.Column(TIME_DTYPE),
        **{c: pa.Column(float, pa.Check.gt(0)) for c in PRICE_COLUMNS},
        **{c: pa.Column(float, pa.Check.ge(0)) for c in VOLUME_COLUMNS},
        "n_trades": pa.Column(int, pa.Check.ge(0)),
        "is_filled": pa.Column(bool),
    },
    strict=True,
    ordered=True,
    unique=["symbol", "open_time"],
)


def validate_bars_schema(bars: pd.DataFrame) -> pd.DataFrame:
    """Validate ``bars`` against the contract and return it unchanged."""
    return BARS_SCHEMA.validate(bars)


def empty_bars() -> pd.DataFrame:
    """Return an empty frame with the bars columns and dtypes."""
    return pd.DataFrame(
        {
            "symbol": pd.Series(dtype=str),
            "open_time": pd.Series(dtype=TIME_DTYPE),
            **{c: pd.Series(dtype=float) for c in (*PRICE_COLUMNS, *VOLUME_COLUMNS)},
            "n_trades": pd.Series(dtype=int),
            "is_filled": pd.Series(dtype=bool),
        }
    )
