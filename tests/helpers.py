"""Test helpers that build fake Binance kline archives."""

import hashlib
import io
import zipfile
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

HOUR_MS = 3_600_000


def kline_row(open_ms: int, price: float = 100.0, *, micros: bool = False) -> list[str]:
    """Return one raw Binance kline row opening at ``open_ms`` (emitted in µs if ``micros``)."""
    scale = 1000 if micros else 1
    close_ms = open_ms + HOUR_MS - 1
    return [
        str(open_ms * scale),
        f"{price:.8f}",
        f"{price * 1.01:.8f}",
        f"{price * 0.99:.8f}",
        f"{price * 1.005:.8f}",
        "10.0",
        str(close_ms * scale + (999 if micros else 0)),
        f"{10.0 * price:.8f}",
        "25",
        "6.0",
        f"{6.0 * price:.8f}",
        "0",
    ]


def zip_bytes(name: str, rows: Iterable[list[str]], header: bool = False) -> bytes:
    """Return a zip archive containing one CSV named ``name`` with ``rows``."""
    lines = [",".join(r) for r in rows]
    if header:
        lines.insert(
            0,
            "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
            "taker_buy_volume,taker_buy_quote_volume,ignore",
        )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, "\n".join(lines) + "\n")
    return buf.getvalue()


def write_archive(path: Path, rows: Iterable[list[str]], header: bool = False) -> Path:
    """Write a kline archive and its matching ``.CHECKSUM`` file to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = zip_bytes(path.with_suffix(".csv").name, rows, header)
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    path.with_name(path.name + ".CHECKSUM").write_text(f"{digest}  {path.name}\n")
    return path


def make_bars(
    closes: list[float],
    *,
    spread: float = 1.0,
    symbol: str = "TESTUSDT",
    start: str = "2024-01-01",
) -> pd.DataFrame:
    """Return contract-conforming hourly bars: open = previous close, high/low = close ± spread."""
    import numpy as np

    from trade_filter_ml.data.schema import BAR_COLUMNS, TIME_DTYPE

    close = np.asarray(closes, dtype=float)
    open_ = np.concatenate([[close[0]], close[:-1]])
    n = len(close)
    return pd.DataFrame(
        {
            "symbol": symbol,
            "open_time": pd.date_range(start, periods=n, freq="h", tz="UTC").astype(TIME_DTYPE),
            "open": open_,
            "high": np.maximum(close, open_) + spread,
            "low": np.minimum(close, open_) - spread,
            "close": close,
            "volume": 10.0,
            "quote_volume": 10.0 * close,
            "taker_buy_base": 5.0,
            "taker_buy_quote": 5.0 * close,
            "n_trades": 10,
            "is_filled": False,
        }
    )[list(BAR_COLUMNS)]
