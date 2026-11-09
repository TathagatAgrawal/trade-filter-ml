"""Market-state feature groups computed from each symbol's bars.

All features are scale-free (log returns, ATR units, ratios, z-scores) so rows from different
instruments are comparable, and causal (rolling windows end at the current bar).
"""

import numpy as np
import pandas as pd

from trade_filter_ml import indicators
from trade_filter_ml.features.base import (
    FEATURE_GROUPS,
    BarFeatureGroup,
    FeatureContext,
    GroupParams,
    safe_divide,
)

LOG2 = np.log(2.0)


def log_returns(close: pd.Series) -> pd.Series:
    """Return one-bar log returns."""
    return pd.Series(np.log(close)).diff()


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """Return the z-score of each value against its trailing ``window`` (including itself)."""
    mean = series.rolling(window, min_periods=window // 2).mean()
    std = series.rolling(window, min_periods=window // 2).std()
    return pd.Series(safe_divide(series - mean, std), index=series.index)


@FEATURE_GROUPS.register("price_return")
class PriceReturn(BarFeatureGroup):
    """How far and how fast price has moved: log returns and distance from moving averages."""

    name = "price_return"

    class Params(GroupParams):
        """Return horizons and moving-average lengths."""

        horizons: tuple[int, ...] = (1, 4, 12, 24, 72)
        sma_windows: tuple[int, ...] = (50, 200)
        atr_window: int = 14

    params_model = Params
    params: Params

    def bar_features(self, bars: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
        """Return log returns over each horizon and SMA distances in ATR units."""
        p = self.params
        close = bars["close"]
        log_close = np.log(close)
        atr = indicators.atr(bars["high"], bars["low"], close, p.atr_window)
        out = {f"ret_{h}": log_close.diff(h) for h in p.horizons}
        for w in p.sma_windows:
            out[f"dist_sma{w}_atr"] = safe_divide(close - indicators.sma(close, w), atr)
        return pd.DataFrame(out)


@FEATURE_GROUPS.register("volatility")
class Volatility(BarFeatureGroup):
    """Volatility level and regime: ATR, range-based estimators and short/long ratios."""

    name = "volatility"

    class Params(GroupParams):
        """Estimator windows."""

        atr_window: int = 14
        short: int = 24
        long: int = 168

    params_model = Params
    params: Params

    def bar_features(self, bars: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
        """Return ATR %, Parkinson and Garman-Klass volatility, and short/long ratios."""
        p = self.params
        h, lo, o, c = bars["high"], bars["low"], bars["open"], bars["close"]
        hl2 = pd.Series(np.log(h / lo) ** 2, index=bars.index)
        co2 = pd.Series(np.log(c / o) ** 2, index=bars.index)

        def parkinson(window: int) -> pd.Series:
            """Return the Parkinson high-low volatility estimate over ``window`` bars."""
            return pd.Series(np.sqrt(hl2.rolling(window).mean() / (4 * LOG2)))

        gk_var = (0.5 * hl2 - (2 * LOG2 - 1) * co2).rolling(p.short).mean()
        r = log_returns(c)
        atr_short = indicators.atr(h, lo, c, p.atr_window)
        atr_long = indicators.atr(h, lo, c, 100)
        return pd.DataFrame(
            {
                "atr_pct": safe_divide(atr_short, c),
                f"parkinson_{p.short}": parkinson(p.short),
                f"parkinson_{p.long}": parkinson(p.long),
                f"garman_klass_{p.short}": np.sqrt(gk_var.clip(lower=0)),
                "vol_ratio": safe_divide(r.rolling(p.short).std(), r.rolling(p.long).std()),
                "atr_ratio": safe_divide(atr_short, atr_long),
            }
        )


@FEATURE_GROUPS.register("trend_noise")
class TrendNoise(BarFeatureGroup):
    """Trending versus mean-reverting conditions: ADX, efficiency ratio, variance ratio, Hurst."""

    name = "trend_noise"

    class Params(GroupParams):
        """Windows and horizons."""

        adx_window: int = 14
        er_windows: tuple[int, ...] = (24, 72)
        vr_horizon: int = 24
        window: int = 168
        hurst_scales: tuple[int, ...] = (1, 2, 4, 8, 16)

    params_model = Params
    params: Params

    def bar_features(self, bars: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
        """Return ADX, efficiency ratios, a variance ratio and an aggregated-variance Hurst."""
        p = self.params
        c = bars["close"]
        log_c = np.log(c)
        r = log_c.diff()
        out = {"adx": indicators.adx(bars["high"], bars["low"], c, p.adx_window)}
        for w in p.er_windows:
            path = r.abs().rolling(w).sum()
            out[f"efficiency_ratio_{w}"] = safe_divide(log_c.diff(w).abs(), path)
        k = p.vr_horizon
        out[f"variance_ratio_{k}"] = safe_divide(
            log_c.diff(k).rolling(p.window).var(), k * r.rolling(p.window).var()
        )
        # Var of k-bar returns scales as k^(2H): H is half the slope of log var on log k.
        log_k = np.log(np.asarray(p.hurst_scales, dtype=float))
        log_var = np.column_stack(
            [np.log(log_c.diff(s).rolling(p.window).var()) for s in p.hurst_scales]
        )
        x = log_k - log_k.mean()
        slope = (log_var - log_var.mean(axis=1, keepdims=True)) @ x / (x @ x)
        out["hurst"] = pd.Series(slope / 2, index=bars.index)
        return pd.DataFrame(out)


@FEATURE_GROUPS.register("classic")
class Classic(BarFeatureGroup):
    """Classic indicators: RSI, MACD histogram, Bollinger %B and bandwidth, stochastic."""

    name = "classic"

    class Params(GroupParams):
        """Indicator lengths."""

        rsi_window: int = 14
        bb_window: int = 20
        bb_k: float = 2.0
        atr_window: int = 14

    params_model = Params
    params: Params

    def bar_features(self, bars: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
        """Return RSI, MACD histogram in ATR units, %B, bandwidth and stochastic %K/%D."""
        p = self.params
        h, lo, c = bars["high"], bars["low"], bars["close"]
        mid, upper, lower = indicators.bollinger(c, p.bb_window, p.bb_k)
        _, _, hist = indicators.macd(c)
        k, d = indicators.stochastic(h, lo, c)
        return pd.DataFrame(
            {
                "rsi": indicators.rsi(c, p.rsi_window),
                "macd_hist_atr": safe_divide(hist, indicators.atr(h, lo, c, p.atr_window)),
                "bb_pct_b": safe_divide(c - lower, upper - lower),
                "bb_bandwidth": safe_divide(upper - lower, mid),
                "stoch_k": k,
                "stoch_d": d,
            }
        )


@FEATURE_GROUPS.register("volume_flow")
class VolumeFlow(BarFeatureGroup):
    """Participation and pressure: relative volume, taker-buy share, illiquidity, close location."""

    name = "volume_flow"

    class Params(GroupParams):
        """Windows."""

        short: int = 24
        long: int = 168

    params_model = Params
    params: Params

    def bar_features(self, bars: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
        """Return volume z-score, taker-buy ratios, relative Amihud and close location."""
        p = self.params
        h, lo, c = bars["high"], bars["low"], bars["close"]
        volume = bars["volume"].where(bars["volume"] > 0)
        log_volume = np.log(volume)
        taker = bars["taker_buy_base"]
        amihud = safe_divide(log_returns(c).abs(), bars["quote_volume"].where(volume.notna()))
        log_amihud = np.log(amihud.rolling(p.short, min_periods=p.short // 2).mean())
        return pd.DataFrame(
            {
                "rel_volume_z": rolling_zscore(log_volume, p.long),
                "taker_buy_ratio": safe_divide(taker, volume),
                f"taker_buy_ratio_{p.short}": safe_divide(
                    taker.rolling(p.short).sum(), bars["volume"].rolling(p.short).sum()
                ),
                "amihud_rel": log_amihud
                - log_amihud.rolling(p.long, min_periods=p.long // 2).mean(),
                "close_location": safe_divide((c - lo) - (h - c), h - lo),
            }
        )


@FEATURE_GROUPS.register("cross_asset")
class CrossAsset(BarFeatureGroup):
    """Market-wide risk state from a reference asset (BTC by default)."""

    name = "cross_asset"

    class Params(GroupParams):
        """Reference symbol and windows."""

        market_symbol: str = "BTCUSDT"
        horizon: int = 24
        short: int = 24
        long: int = 168
        atr_window: int = 14

    params_model = Params
    params: Params

    def bar_features(self, bars: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
        """Return the reference asset's return, ATR % and volatility ratio, aligned by time."""
        p = self.params
        market = ctx.symbol_bars(p.market_symbol)
        if market.empty:
            nan = pd.Series(np.nan, index=bars.index)
            return pd.DataFrame({"mkt_ret": nan, "mkt_atr_pct": nan, "mkt_vol_ratio": nan})
        c = market["close"]
        r = log_returns(c)
        series = pd.DataFrame(
            {
                "mkt_ret": np.log(c).diff(p.horizon),
                "mkt_atr_pct": safe_divide(
                    indicators.atr(market["high"], market["low"], c, p.atr_window), c
                ),
                "mkt_vol_ratio": safe_divide(r.rolling(p.short).std(), r.rolling(p.long).std()),
            }
        )
        series.index = pd.DatetimeIndex(market["open_time"])
        aligned = series.reindex(pd.DatetimeIndex(bars["open_time"]))
        return aligned.reset_index(drop=True)
