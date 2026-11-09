"""The labels data contract: one row per event, describing how its trade actually ended."""

import pandas as pd
import pandera.pandas as pa

from trade_filter_ml.data.schema import TIME_DTYPE

LABEL_COLUMNS = (
    "event_id",
    "t1",
    "exit_reason",
    "exit_price",
    "gross_return",
    "net_return",
    "r_multiple",
    "risk",
    "label",
    "uniqueness",
    "weight",
)

EXIT_REASONS = ("tp", "sl", "vertical")

LABELS_SCHEMA = pa.DataFrameSchema(
    {
        "event_id": pa.Column(str, unique=True),
        "t1": pa.Column(TIME_DTYPE),
        "exit_reason": pa.Column(str, pa.Check.isin(EXIT_REASONS)),
        "exit_price": pa.Column(float, pa.Check.gt(0)),
        "gross_return": pa.Column(float),
        "net_return": pa.Column(float),
        "r_multiple": pa.Column(float),
        "risk": pa.Column(float, pa.Check.gt(0)),
        "label": pa.Column("int8", pa.Check.isin([0, 1])),
        "uniqueness": pa.Column(float, pa.Check.in_range(0, 1, include_min=False)),
        "weight": pa.Column(float, pa.Check.gt(0)),
    },
    strict=True,
    ordered=True,
)


def validate_labels_schema(labels: pd.DataFrame) -> pd.DataFrame:
    """Validate ``labels`` against the contract and return it unchanged."""
    return LABELS_SCHEMA.validate(labels)
