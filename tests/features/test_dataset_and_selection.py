"""Dataset assembly and feature-selection helpers."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from tests.features.test_features import FEATURES, pipeline
from trade_filter_ml.dataset.build import META_COLUMNS, build_dataset, dataset_summary, to_markdown
from trade_filter_ml.features.build import feature_columns
from trade_filter_ml.features.selection import (
    correlation_clusters,
    drop_near_duplicates,
    importance_stability,
    permutation_importance_by_fold,
    stable_features,
)
from trade_filter_ml.synthetic import SyntheticConfig, generate


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    """Return a dev dataset built from synthetic bars."""
    bars = generate(SyntheticConfig(n_bars=2000, symbols=("AUSDT", "BUSDT"))).bars
    events, labels, features = pipeline(bars)
    return build_dataset(events, labels, features, "dev")


def test_dataset_keeps_labeled_events_with_metadata(table: pd.DataFrame) -> None:
    """Rows carry every metadata column, all features, and are sorted by signal time."""
    assert list(table.columns[: len(META_COLUMNS)]) == list(META_COLUMNS)
    assert len(feature_columns(table)) == len(feature_columns(pipeline_columns()))
    assert table["signal_time"].is_monotonic_increasing
    assert (table["period"] == "dev").all()


def pipeline_columns() -> pd.DataFrame:
    """Return an empty frame with the configured feature columns (for counting)."""
    bars = generate(SyntheticConfig(n_bars=600, symbols=("AUSDT",))).bars
    return pipeline(bars, FEATURES)[2]


def test_infinite_feature_values_become_missing(table: pd.DataFrame) -> None:
    """Infinite feature values are stored as NaN so imputers can handle them."""
    events = table[["event_id", "strategy", "symbol", "signal_time", "t0", "side"]].assign(
        entry_price=1.0, atr_at_signal=1.0
    )
    labels = table[
        [
            "event_id",
            "t1",
            "exit_reason",
            "label",
            "weight",
            "uniqueness",
            "net_return",
            "r_multiple",
            "risk",
        ]
    ].assign(exit_price=1.0, gross_return=0.0)
    features = table[["event_id", *feature_columns(table)]].copy()
    features.iloc[0, 1] = np.inf
    rebuilt = build_dataset(events, labels, features, "dev")
    assert np.isnan(rebuilt[feature_columns(table)[0]].iloc[0])


def test_summary_and_report(table: pd.DataFrame) -> None:
    """The summary reports size, effective size and balance; the report renders per strategy."""
    summary = dataset_summary(table)
    assert summary["rows"] == len(table)
    assert 0 < summary["effective_n"] <= len(table)
    assert "## donchian" in to_markdown({"donchian": table}, "Dataset")


def test_correlation_clusters_group_near_duplicates() -> None:
    """A feature and a noisy rescaled copy cluster together; an independent one stays apart."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    frame = pd.DataFrame(
        {"x": x, "x_copy": 3 * x + rng.normal(0, 0.01, 500), "y": rng.normal(size=500)}
    )
    assert correlation_clusters(frame, 0.9) == [["x", "x_copy"], ["y"]]
    frame.loc[:10, "x"] = np.nan
    assert drop_near_duplicates(frame, 0.9) == ["x_copy", "y"]


def test_permutation_importance_finds_the_informative_feature() -> None:
    """Only the feature that drives the label is important, in every fold."""
    rng = np.random.default_rng(0)
    n = 2000
    frame = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n)})
    y = pd.Series((frame["signal"] + rng.normal(0, 0.5, n) > 0).astype(int))
    w = pd.Series(np.ones(n))
    splits = list(KFold(4).split(frame))
    by_fold = permutation_importance_by_fold(LogisticRegression, frame, y, w, splits)
    summary = importance_stability(by_fold)
    assert summary.index[0] == "signal"
    assert summary.loc["signal", "positive_share"] == 1.0
    assert stable_features(by_fold) == ["signal"]
