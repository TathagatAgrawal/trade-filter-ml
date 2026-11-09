"""Join events, labels and features into the model-ready table, one row per labeled event.

Rows keep the metadata later stages need: ``t0``/``t1`` for purging, ``weight`` for training,
``net_return``/``r_multiple`` for the trade ledger, and ``period`` so dev and holdout rows can never
be confused. Uniqueness weights come from the labels' scope (one strategy); a model pooled across
strategies must recompute them over the pooled events.
"""

import numpy as np
import pandas as pd
import pandera.pandas as pa

from trade_filter_ml.data.schema import TIME_DTYPE
from trade_filter_ml.features.build import SEPARATOR, feature_columns
from trade_filter_ml.labeling.weights import average_uniqueness, sample_weights

META_COLUMNS = (
    "event_id",
    "strategy",
    "symbol",
    "signal_time",
    "t0",
    "t1",
    "side",
    "label",
    "weight",
    "uniqueness",
    "net_return",
    "r_multiple",
    "risk",
    "exit_reason",
    "period",
)

DATASET_SCHEMA = pa.DataFrameSchema(
    {
        "event_id": pa.Column(str, unique=True),
        "strategy": pa.Column(str),
        "symbol": pa.Column(str),
        "signal_time": pa.Column(TIME_DTYPE),
        "t0": pa.Column(TIME_DTYPE),
        "t1": pa.Column(TIME_DTYPE),
        "side": pa.Column("int8", pa.Check.isin([-1, 1])),
        "label": pa.Column("int8", pa.Check.isin([0, 1])),
        "weight": pa.Column(float, pa.Check.gt(0)),
        "uniqueness": pa.Column(float, pa.Check.in_range(0, 1, include_min=False)),
        "net_return": pa.Column(float),
        "r_multiple": pa.Column(float),
        "risk": pa.Column(float, pa.Check.gt(0)),
        "exit_reason": pa.Column(str),
        "period": pa.Column(str, pa.Check.isin(["dev", "holdout"])),
    },
    checks=[
        pa.Check(lambda df: df["t1"] > df["t0"], error="t1 must follow t0"),
        pa.Check(lambda df: df["t0"] > df["signal_time"], error="t0 must follow signal_time"),
    ],
    strict=False,
)


def build_dataset(
    events: pd.DataFrame, labels: pd.DataFrame, features: pd.DataFrame, period: str
) -> pd.DataFrame:
    """Return validated rows for every event that has both a label and features."""
    table = events.merge(labels, on="event_id", validate="one_to_one").merge(
        features, on="event_id", validate="one_to_one"
    )
    table["period"] = period
    features_only = feature_columns(features)
    table[features_only] = table[features_only].astype(float).replace([np.inf, -np.inf], np.nan)
    table = table[[*META_COLUMNS, *features_only]].sort_values("signal_time", ignore_index=True)
    return DATASET_SCHEMA.validate(table)


def pooled_dataset(
    tables: dict[str, pd.DataFrame], bar: pd.Timedelta, *, by_return: bool = False
) -> pd.DataFrame:
    """Stack per-strategy datasets for one pooled model (experiment E3).

    Uniqueness and weights are recomputed over the pooled events, because trades of different
    strategies overlap too; a one-hot ``strategy__is_<name>`` feature identifies each row's rule.
    Strategy-specific signal features are missing for the other strategies' rows.
    """
    pooled = pd.concat(tables.values(), ignore_index=True)
    pooled = pooled.sort_values(["signal_time", "event_id"], ignore_index=True)
    pooled["uniqueness"] = average_uniqueness(pooled["t0"], pooled["t1"], bar)
    pooled["weight"] = sample_weights(
        pooled["uniqueness"].to_numpy(), pooled["net_return"].to_numpy(), by_return=by_return
    )
    for name in sorted(tables):
        pooled[f"strategy{SEPARATOR}is_{name}"] = (pooled["strategy"] == name).astype(float)
    return DATASET_SCHEMA.validate(pooled)


def dataset_summary(table: pd.DataFrame) -> dict[str, float]:
    """Return rows, effective size, label balance, feature count and missingness of one table."""
    features = feature_columns(table)
    return {
        "rows": float(len(table)),
        "effective_n": float(table["uniqueness"].sum()),
        "positive_rate": float(table["label"].mean()),
        "features": float(len(features)),
        "rows_with_missing": float(table[features].isna().any(axis=1).mean()),
    }


def to_markdown(tables: dict[str, pd.DataFrame], title: str) -> str:
    """Render per-strategy summaries, feature-group counts and most-missing features."""
    summary = pd.DataFrame({name: dataset_summary(t) for name, t in tables.items()}).T
    lines = [f"# {title}", "", summary.to_markdown(floatfmt=".3f"), ""]
    for name, table in tables.items():
        features = feature_columns(table)
        groups = pd.Series([f.split("__", 1)[0] for f in features]).value_counts()
        missing = table[features].isna().mean().sort_values(ascending=False).head(8)
        lines += [
            f"## {name}",
            "",
            groups.rename("features").to_frame().to_markdown(),
            "",
            "Most-missing features (imputed inside each training fold):",
            "",
            missing.rename("missing_share").to_frame().to_markdown(floatfmt=".4f"),
            "",
        ]
    return "\n".join(lines)
