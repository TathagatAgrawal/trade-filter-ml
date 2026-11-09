"""Feature leakage, scale-invariance and correctness tests across every registered group."""

import numpy as np
import pandas as pd
import pytest

from tests.helpers import make_bars
from trade_filter_ml.config import CostConfig, FeatureConfig, LabelingConfig, StrategyConfig
from trade_filter_ml.events.build import build_events
from trade_filter_ml.features.base import FEATURE_GROUPS, ResolvedTrades
from trade_filter_ml.features.build import build_features, columns_in_groups, feature_columns
from trade_filter_ml.labeling.labels import label_events
from trade_filter_ml.strategies import build_strategy
from trade_filter_ml.synthetic import SyntheticConfig, generate

BAR = pd.Timedelta(hours=1)
SYMBOLS = ("AUSDT", "BUSDT")
FEATURES = FeatureConfig(params={"cross_asset": {"market_symbol": "AUSDT"}})
STRATEGY = StrategyConfig(name="donchian")
LABELING = LabelingConfig(backend="reference")
CUT = 2400


def pipeline(
    bars: pd.DataFrame, cfg: FeatureConfig = FEATURES
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run events -> labels -> features on ``bars``; return all three tables."""
    start, end = bars["open_time"].min(), bars["open_time"].max() + BAR
    events = build_events(bars, STRATEGY, atr_window=14, bar=BAR, start=start, end=end)
    labels = label_events(events, bars, LABELING, CostConfig(), BAR)
    strategies = {"donchian": build_strategy(STRATEGY)}
    return events, labels, build_features(events, bars, labels, strategies, cfg, BAR)


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    """Return synthetic bars for two symbols."""
    return generate(SyntheticConfig(n_bars=3200, symbols=SYMBOLS)).bars


@pytest.fixture(scope="module")
def built(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return events, labels and features for the synthetic bars."""
    return pipeline(bars)


def test_default_config_covers_every_group_with_40_to_80_features(
    built: tuple[pd.DataFrame, ...],
) -> None:
    """Every registered group is configured, columns are namespaced, and the count fits."""
    _, _, features = built
    assert set(FEATURES.groups) == set(FEATURE_GROUPS.names())
    columns = feature_columns(features)
    assert 40 <= len(columns) <= 80
    assert {c.split("__")[0] for c in columns} == set(FEATURES.groups)
    assert columns_in_groups(features, ["side"]) == ["side__side"]


def test_features_are_mostly_populated(built: tuple[pd.DataFrame, ...]) -> None:
    """After warm-up, every feature has values (no group silently returns all NaN)."""
    _, _, features = built
    late = features.iloc[len(features) // 2 :]
    assert late[feature_columns(features)].notna().mean().min() > 0.9


def test_whole_pipeline_is_causal(bars: pd.DataFrame, built: tuple[pd.DataFrame, ...]) -> None:
    """Perturbing bars after a cut-off leaves every feature of earlier decisions unchanged.

    Events, labels and features are all rebuilt from the perturbed bars, so this also covers
    strategy state: only trades that exited before a signal may influence it.
    """
    events, _, features = built
    perturbed = bars.copy()
    cut_time = bars["open_time"].iloc[CUT]
    later = perturbed["open_time"] > cut_time
    rng = np.random.default_rng(1)
    factor = np.exp(rng.normal(0, 0.05, later.sum()))
    for col in ("open", "high", "low", "close"):
        perturbed.loc[later, col] = perturbed.loc[later, col].to_numpy() * factor
    perturbed.loc[later, "volume"] = perturbed.loc[later, "volume"].to_numpy() * 2.5
    _, _, features_perturbed = pipeline(perturbed)

    decided_early = events.loc[events["signal_time"] + BAR <= cut_time, "event_id"]
    assert len(decided_early) > 50
    original = features.set_index("event_id").loc[decided_early]
    changed = features_perturbed.set_index("event_id").loc[decided_early]
    pd.testing.assert_frame_equal(original, changed)


def test_features_are_scale_free(bars: pd.DataFrame, built: tuple[pd.DataFrame, ...]) -> None:
    """Rescaling all prices by 100 and volumes by 7 leaves every feature unchanged."""
    _, _, features = built
    scaled = bars.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] *= 100.0
    for col in ("volume", "taker_buy_base"):
        scaled[col] *= 7.0
    for col in ("quote_volume", "taker_buy_quote"):
        scaled[col] *= 700.0
    _, _, rescaled = pipeline(scaled)
    columns = feature_columns(features)
    np.testing.assert_allclose(
        rescaled[columns].to_numpy(), features[columns].to_numpy(), rtol=1e-6, atol=1e-9
    )


def test_resolved_trades_only_count_exits_before_the_signal() -> None:
    """Trades exiting at 10:00, 20:00 and 30:00 with labels 1, 0, 1, queried at various times."""
    day = pd.Timestamp("2024-01-01", tz="UTC")
    trades = pd.DataFrame(
        {
            "event_id": ["a", "b", "c"],
            "strategy": "donchian",
            "t1": [day + pd.Timedelta(hours=h) for h in (10, 20, 30)],
            "label": [1, 0, 1],
            "r_multiple": [1.0, -1.0, 2.0],
        }
    )
    resolved = ResolvedTrades(trades)
    as_of = pd.Series([day + pd.Timedelta(hours=h) for h in (9, 19, 20, 35)])
    win, mean_r = resolved.last_n_stats("donchian", as_of, 2)
    # 09:00 and 19:00: fewer than 2 exited trades -> NaN; 20:00: trades 1-2; 35:00: trades 2-3.
    np.testing.assert_allclose(win, [np.nan, np.nan, 0.5, 0.5])
    np.testing.assert_allclose(mean_r, [np.nan, np.nan, 0.0, 0.5])
    win1, _ = resolved.last_n_stats("donchian", as_of, 1)
    np.testing.assert_allclose(win1, [np.nan, 1.0, 0.0, 1.0])


def test_tied_exits_resolve_independently_of_later_trades() -> None:
    """With two trades exiting on one bar, the last-1 window picks the same one whatever follows.

    An unstable sort let later trades reorder earlier ties, so a future trade could change a
    past feature; the end-to-end causality test caught it.
    """
    day = pd.Timestamp("2024-01-01", tz="UTC")
    tied = pd.DataFrame(
        {
            "event_id": ["b", "a"],
            "strategy": "donchian",
            "t1": [day, day],
            "label": [0, 1],
            "r_multiple": [-1.0, 1.0],
        }
    )
    as_of = pd.Series([day])
    alone, _ = ResolvedTrades(tied).last_n_stats("donchian", as_of, 1)
    later = pd.DataFrame(
        {
            "event_id": [f"z{i}" for i in range(50)],
            "strategy": "donchian",
            "t1": [day + pd.Timedelta(hours=i + 1) for i in range(50)],
            "label": 1,
            "r_multiple": 1.0,
        }
    )
    with_future, _ = ResolvedTrades(pd.concat([later, tied])).last_n_stats("donchian", as_of, 1)
    np.testing.assert_array_equal(alone, with_future)
    assert alone[0] == 0.0  # ties ordered by event_id: "a" then "b", so the last one is "b"


def test_open_trade_outcome_never_reaches_strategy_state(
    bars: pd.DataFrame, built: tuple[pd.DataFrame, ...]
) -> None:
    """Flipping the outcome of every trade still open at a signal leaves that signal's state."""
    events, labels, features = built
    target = events.iloc[len(events) // 2]
    still_open = labels["t1"] > target["signal_time"]
    flipped = labels.copy()
    flipped.loc[still_open, "label"] = 1 - flipped.loc[still_open, "label"]
    flipped.loc[still_open, "r_multiple"] *= -1
    strategies = {"donchian": build_strategy(STRATEGY)}
    rebuilt = build_features(events, bars, flipped, strategies, FEATURES, BAR)
    columns = columns_in_groups(features, ["strategy_state"])
    row = features["event_id"] == target["event_id"]
    pd.testing.assert_frame_equal(features.loc[row, columns], rebuilt.loc[row, columns])


def test_shift_bars_samples_earlier_bars() -> None:
    """With ``shift_bars=1`` the one-bar return is the previous bar's return."""
    closes = [100.0 * 1.01**i for i in range(300)] + [150.0, 160.0, 170.0]
    frame = make_bars(closes)
    events = pd.DataFrame(
        {
            "event_id": ["e"],
            "strategy": ["donchian"],
            "symbol": [frame["symbol"].iloc[0]],
            "signal_time": [frame["open_time"].iloc[301]],
            "t0": [frame["open_time"].iloc[302]],
            "side": np.array([1], dtype=np.int8),
            "entry_price": [frame["open"].iloc[302]],
            "atr_at_signal": [1.0],
        }
    )
    labels = pd.DataFrame(columns=["event_id", "t1", "label", "r_multiple"])
    strategies = {"donchian": build_strategy(STRATEGY)}
    for shift, expected in ((0, np.log(160 / 150)), (1, np.log(150 / closes[299]))):
        cfg = FeatureConfig(groups=("price_return",), shift_bars=shift)
        feats = build_features(events, frame, labels, strategies, cfg, BAR)
        assert feats["price_return__ret_1"].iloc[0] == pytest.approx(expected)


def test_calendar_uses_the_decision_time() -> None:
    """A signal on the 23:00 bar is decided at 00:00, so hour_sin is 0 and hour_cos is 1."""
    frame = make_bars([100.0] * 30, start="2024-01-01")
    events = pd.DataFrame(
        {
            "event_id": ["e"],
            "strategy": ["donchian"],
            "symbol": [frame["symbol"].iloc[0]],
            "signal_time": [frame["open_time"].iloc[23]],
            "t0": [frame["open_time"].iloc[24]],
            "side": np.array([-1], dtype=np.int8),
            "entry_price": [100.0],
            "atr_at_signal": [1.0],
        }
    )
    labels = pd.DataFrame(columns=["event_id", "t1", "label", "r_multiple"])
    cfg = FeatureConfig(groups=("calendar", "side"))
    feats = build_features(events, frame, labels, {}, cfg, BAR).iloc[0]
    assert feats["calendar__hour_sin"] == pytest.approx(0.0, abs=1e-12)
    assert feats["calendar__hour_cos"] == pytest.approx(1.0)
    assert feats["side__side"] == -1.0
