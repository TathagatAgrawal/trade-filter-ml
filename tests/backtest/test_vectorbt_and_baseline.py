"""vectorbt replay agrees with the path-aware labels; the baseline runs end to end."""

import pandas as pd
import pytest

from trade_filter_ml.backtest.baseline import REPORT_COLUMNS, baseline_metrics, to_markdown
from trade_filter_ml.backtest.vectorbt_adapter import cross_check
from trade_filter_ml.config import BacktestConfig, CostConfig, LabelingConfig, StrategyConfig
from trade_filter_ml.events.build import build_events
from trade_filter_ml.labeling.labels import label_events
from trade_filter_ml.synthetic import SyntheticConfig, generate

BAR = pd.Timedelta(hours=1)
LABELING = LabelingConfig(backend="reference")


@pytest.fixture(scope="module")
def market() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return synthetic bars, Donchian events and reference labels."""
    bars = generate(SyntheticConfig(n_bars=24 * 200, symbols=("AUSDT", "BUSDT"))).bars
    start, end = bars["open_time"].min(), bars["open_time"].max() + BAR
    events = build_events(
        bars, StrategyConfig(name="donchian"), atr_window=14, bar=BAR, start=start, end=end
    )
    labels = label_events(events, bars, LABELING, CostConfig(), BAR)
    return bars, events, labels


def test_vectorbt_matches_reference_labels(market: tuple[pd.DataFrame, ...]) -> None:
    """Replayed through vectorbt, every sampled trade has the same gross outcome sign."""
    bars, events, labels = market
    check = cross_check(events, bars, labels, LABELING, sample_size=150)
    assert check["n"] > 100
    assert check["gross_sign_differs"] == 0.0
    assert check["median_abs_return_gap"] < 1e-12


def test_baseline_metrics_cover_the_report(market: tuple[pd.DataFrame, ...]) -> None:
    """The baseline produces every reported metric for the labeled trades."""
    bars, events, labels = market
    start, end = bars["open_time"].min(), bars["open_time"].max()
    metrics = baseline_metrics(events, labels, BacktestConfig(), start, end)
    assert metrics["trades"] == len(labels)
    assert set(REPORT_COLUMNS) <= set(metrics)
    text = to_markdown({("donchian", "reference, 1x costs"): metrics}, "Baseline", "note")
    assert "donchian" in text and "expectancy_r" in text
