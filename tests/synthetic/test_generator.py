"""Tests that the synthetic markets have exactly the structure they claim."""

import numpy as np
import pandas as pd
import pytest

from trade_filter_ml.data.validate import validate_bars
from trade_filter_ml.synthetic import SyntheticConfig, SyntheticData, generate


@pytest.fixture(scope="module")
def worlds() -> dict[str, SyntheticData]:
    """Generate the null and planted worlds once for the module."""
    return {w: generate(SyntheticConfig(world=w)) for w in ("null", "planted")}  # type: ignore[misc]


def variance_ratio(data: SyntheticData, symbol: str, regime: str, horizon: int = 24) -> float:
    """Return the variance ratio of ``symbol`` over windows lying entirely inside ``regime``."""
    close = data.bars.loc[data.bars["symbol"] == symbol, "close"].to_numpy()
    r1 = np.diff(np.log(close), prepend=np.nan)
    rh = pd.Series(np.log(close)).diff(horizon).to_numpy()
    in_regime = data.regimes.to_numpy() == regime
    inside = pd.Series(in_regime.astype(int)).rolling(horizon).sum().to_numpy() == horizon
    return float(np.nanvar(rh[inside]) / (horizon * np.nanvar(r1[in_regime])))


def test_generation_is_deterministic() -> None:
    """The same config yields identical bars."""
    cfg = SyntheticConfig(n_bars=200)
    pd.testing.assert_frame_equal(generate(cfg).bars, generate(cfg).bars)


def test_bars_pass_quality_checks(worlds: dict[str, SyntheticData]) -> None:
    """Synthetic bars satisfy the schema and every structural quality check."""
    for data in worlds.values():
        report = validate_bars(data.bars, pd.Timedelta(hours=1), label="synthetic")
        assert report.ok, report.issues


def test_both_regimes_occur_and_persist(worlds: dict[str, SyntheticData]) -> None:
    """Each regime covers a meaningful share of time and regimes last many bars."""
    regimes = worlds["planted"].regimes
    shares = regimes.value_counts(normalize=True)
    assert shares.min() > 0.2
    n_switches = int((regimes != regimes.shift()).sum()) - 1
    assert len(regimes) / max(n_switches, 1) > 50


def test_null_world_has_no_return_structure(worlds: dict[str, SyntheticData]) -> None:
    """In the null world returns are unpredictable in both regimes (variance ratio near 1)."""
    for regime in ("trend", "revert"):
        assert variance_ratio(worlds["null"], "SYN1USDT", regime) == pytest.approx(1.0, abs=0.25)


def test_planted_world_trends_and_reverts_by_regime(worlds: dict[str, SyntheticData]) -> None:
    """In the planted world the trend regime trends and the revert regime mean-reverts."""
    for symbol in ("SYN1USDT", "SYN3USDT"):
        assert variance_ratio(worlds["planted"], symbol, "trend") > 1.5
        assert variance_ratio(worlds["planted"], symbol, "revert") < 0.8


def test_regime_is_visible_in_volatility(worlds: dict[str, SyntheticData]) -> None:
    """The trend regime is more volatile, so volatility features can identify it."""
    data = worlds["null"]
    close = data.bars.loc[data.bars["symbol"] == "SYN1USDT", "close"].to_numpy()
    r = np.diff(np.log(close), prepend=np.nan)
    trend = data.regimes.to_numpy() == "trend"
    assert np.nanstd(r[trend]) > 1.5 * np.nanstd(r[~trend])


def test_symbols_are_correlated(worlds: dict[str, SyntheticData]) -> None:
    """Shocks share a market factor, as crypto pairs do."""
    bars = worlds["null"].bars
    wide = bars.pivot_table(index="open_time", columns="symbol", values="close")
    corr = np.log(wide).diff().corr().to_numpy()
    off_diagonal = corr[~np.eye(len(corr), dtype=bool)]
    assert 0.45 < off_diagonal.mean() < 0.75
