"""Synthetic multi-symbol hourly bars with a known regime structure, for tests and smoke runs.

A shared two-state Markov regime drives every symbol:

- ``trend`` (high volatility): in the planted world, returns carry a slowly varying, persistent
  drift, so breakouts tend to follow through.
- ``revert`` (low volatility): in the planted world, prices are pulled back toward a moving
  anchor, so breakouts tend to fail and fades tend to work.

In the null world both regimes keep their volatility levels but have no drift or reversion,
so volatility features exist yet carry no information about trade outcomes. A pipeline run on
the null world must find no lift (negative control); on the planted world it must find lift and
rely on volatility-regime features (positive control).

Each hour is simulated as ``substeps`` sub-bar increments constrained to sum to the hourly
return, which gives realistic open/high/low/close relationships.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from trade_filter_ml.config.schemas import FrozenModel
from trade_filter_ml.data.schema import BAR_COLUMNS, TIME_DTYPE, validate_bars_schema

World = Literal["null", "planted"]
REGIMES = ("trend", "revert")


class SyntheticConfig(FrozenModel):
    """Parameters of the synthetic market."""

    world: World = "planted"
    symbols: tuple[str, ...] = ("SYN1USDT", "SYN2USDT", "SYN3USDT", "SYN4USDT", "SYN5USDT")
    start: str = "2020-01-01"
    n_bars: int = 24 * 365 * 3
    substeps: int = 12
    p_stay: float = 0.995  # regime persistence; mean duration 1 / (1 - p_stay) bars
    sigma_trend: float = 0.012
    sigma_revert: float = 0.006
    drift_persistence: float = 0.98
    drift_noise: float = 0.0006
    reversion_speed: float = 0.05
    anchor_span: int = 48
    market_correlation: float = 0.6
    start_price: float = 100.0
    seed: int = 7


@dataclass(frozen=True)
class SyntheticData:
    """Generated bars plus the ground-truth regime of every bar."""

    bars: pd.DataFrame
    regimes: pd.Series  # indexed by open_time, values in REGIMES


def simulate_regimes(n: int, p_stay: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate a symmetric two-state Markov chain; 0 = trend, 1 = revert."""
    switches = rng.random(n) > p_stay
    switches[0] = False
    start = rng.integers(0, 2)
    return ((start + np.cumsum(switches)) % 2).astype(np.int8)


def simulate_log_returns(
    cfg: SyntheticConfig, regimes: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Simulate hourly log returns, shape ``(n_bars, n_symbols)``, with correlated shocks."""
    n, k = len(regimes), len(cfg.symbols)
    rho = cfg.market_correlation
    shocks = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1 - rho) * rng.standard_normal(
        (n, k)
    )
    sigma = np.where(regimes == 0, cfg.sigma_trend, cfg.sigma_revert)[:, None]
    if cfg.world == "null":
        return np.asarray(sigma * shocks)

    returns = np.empty((n, k))
    drift = np.zeros(k)
    log_price = np.zeros(k)
    anchor = np.zeros(k)
    alpha = 2.0 / (cfg.anchor_span + 1)
    drift_shocks = rng.standard_normal((n, k)) * cfg.drift_noise
    for t in range(n):
        drift = cfg.drift_persistence * drift + drift_shocks[t]
        mean = drift if regimes[t] == 0 else -cfg.reversion_speed * (log_price - anchor)
        returns[t] = mean + sigma[t] * shocks[t]
        log_price = log_price + returns[t]
        anchor = anchor + alpha * (log_price - anchor)
    return returns


def _bars_for_symbol(
    symbol: str,
    log_returns: np.ndarray,
    sigma: np.ndarray,
    times: pd.DatetimeIndex,
    cfg: SyntheticConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Build OHLCV bars for one symbol from its hourly log returns."""
    n, m = len(log_returns), cfg.substeps
    noise = rng.standard_normal((n, m)) * (sigma[:, None] / np.sqrt(m))
    steps = noise - noise.mean(axis=1, keepdims=True) + log_returns[:, None] / m
    close_log = np.log(cfg.start_price) + np.cumsum(log_returns)
    open_log = np.concatenate([[np.log(cfg.start_price)], close_log[:-1]])
    path = open_log[:, None] + np.cumsum(steps, axis=1)
    open_, close = np.exp(open_log), np.exp(close_log)
    # The path ends at the close only up to rounding, so bound high/low by open and close exactly.
    high = np.maximum(np.exp(path.max(axis=1)), np.maximum(open_, close))
    low = np.minimum(np.exp(path.min(axis=1)), np.minimum(open_, close))

    activity = np.abs(log_returns) / sigma
    volume = rng.lognormal(mean=6.0, sigma=0.4, size=n) * (0.5 + activity)
    pressure = np.tanh(log_returns / sigma)
    taker_share = np.clip(0.5 + 0.15 * pressure + rng.normal(0, 0.05, n), 0.01, 0.99)
    vwap = np.exp(path.mean(axis=1))
    return pd.DataFrame(
        {
            "symbol": symbol,
            "open_time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": volume * vwap,
            "taker_buy_base": volume * taker_share,
            "taker_buy_quote": volume * taker_share * vwap,
            "n_trades": np.maximum(1, (volume / 2).round()).astype(int),
            "is_filled": False,
        }
    )


def generate(cfg: SyntheticConfig | None = None) -> SyntheticData:
    """Generate synthetic bars and ground-truth regimes; deterministic for a given config."""
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    times = pd.DatetimeIndex(
        pd.date_range(cfg.start, periods=cfg.n_bars, freq="h", tz="UTC").astype(TIME_DTYPE)
    )
    regimes = simulate_regimes(cfg.n_bars, cfg.p_stay, rng)
    returns = simulate_log_returns(cfg, regimes, rng)
    sigma = np.where(regimes == 0, cfg.sigma_trend, cfg.sigma_revert).astype(float)
    frames = [
        _bars_for_symbol(symbol, returns[:, i], sigma, times, cfg, rng)
        for i, symbol in enumerate(cfg.symbols)
    ]
    bars = validate_bars_schema(pd.concat(frames, ignore_index=True)[list(BAR_COLUMNS)])
    labels = pd.Series(np.asarray(REGIMES)[regimes], index=times, name="regime")
    return SyntheticData(bars=bars, regimes=labels)
