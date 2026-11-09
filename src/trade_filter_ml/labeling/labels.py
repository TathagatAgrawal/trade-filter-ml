"""Assemble meta-labels: barrier outcomes, returns after costs, the binary label and weights.

``net_return = side × (exit / entry − 1) − round-trip cost`` and ``label = 1[net_return > 0]``, so a
vertical-barrier exit takes the sign of its net return and costs can flip a small gross win into a
loss. ``r_multiple`` divides the net return by the initial ``risk`` (stop distance / entry price).
"""

import numpy as np
import pandas as pd

from trade_filter_ml.config import CostConfig, LabelingConfig
from trade_filter_ml.labeling.barriers import barrier_outcomes
from trade_filter_ml.labeling.schema import LABEL_COLUMNS, validate_labels_schema
from trade_filter_ml.labeling.weights import average_uniqueness, sample_weights


def label_events(
    events: pd.DataFrame,
    bars: pd.DataFrame,
    cfg: LabelingConfig,
    costs: CostConfig,
    bar: pd.Timedelta,
) -> pd.DataFrame:
    """Return validated labels for ``events``; events without a full holding window are dropped.

    Uniqueness is computed across all events passed in, so pass exactly the training scope
    (one strategy by default; several for a pooled model).
    """
    outcomes = barrier_outcomes(events, bars, cfg, bar)
    merged = events.merge(outcomes, on="event_id", how="inner", validate="one_to_one")
    side = merged["side"].to_numpy(dtype=float)
    entry = merged["entry_price"].to_numpy()
    gross = side * (merged["exit_price"].to_numpy() / entry - 1.0)
    net = gross - costs.round_trip
    risk = cfg.sl_mult * merged["atr_at_signal"].to_numpy() / entry
    uniqueness = average_uniqueness(merged["t0"], merged["t1"], bar)
    labels = pd.DataFrame(
        {
            "event_id": merged["event_id"],
            "t1": merged["t1"],
            "exit_reason": merged["exit_reason"].astype(str),
            "exit_price": merged["exit_price"].astype(float),
            "gross_return": gross,
            "net_return": net,
            "r_multiple": net / risk,
            "risk": risk,
            "label": (net > 0).astype(np.int8),
            "uniqueness": uniqueness,
            "weight": sample_weights(uniqueness, net, by_return=cfg.weight_by_return),
        }
    )[list(LABEL_COLUMNS)]
    return validate_labels_schema(labels.reset_index(drop=True))


def outcome_mismatch(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
    """Compare two label sets on shared events: share with a different label, exit reason or t1."""
    joined = a.merge(b, on="event_id", suffixes=("_a", "_b"))
    if joined.empty:
        return {"n": 0, "label": float("nan"), "exit_reason": float("nan"), "t1": float("nan")}
    return {
        "n": len(joined),
        "label": float((joined["label_a"] != joined["label_b"]).mean()),
        "exit_reason": float((joined["exit_reason_a"] != joined["exit_reason_b"]).mean()),
        "t1": float((joined["t1_a"] != joined["t1_b"]).mean()),
    }
