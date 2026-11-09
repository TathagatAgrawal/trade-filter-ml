"""Turn raw Binance kline archives into one versioned, validated bars Parquet file.

Steps per symbol: parse every archive (millisecond timestamps until 2024, microseconds after),
drop exact duplicates, resolve conflicting duplicates (monthly archives win over daily ones),
reindex onto a complete bar grid and mark synthesized gap bars with ``is_filled``. The output
directory ``<clean_dir>/v<CLEANING_VERSION>/`` holds ``bars_<interval>.parquet`` and a
``manifest.json`` recording source hashes, per-symbol statistics and the output hash.
"""

import io
import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade_filter_ml.data.binance import sha256_file, symbol_dir
from trade_filter_ml.data.schema import BAR_COLUMNS, TIME_DTYPE, validate_bars_schema

# Bump whenever cleaning logic changes, so old and new outputs never mix.
CLEANING_VERSION = 1

RAW_COLUMNS = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "n_trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
)
# Binance timestamps above this are microseconds (2025+), below it milliseconds.
MICROSECOND_THRESHOLD = 10**14


@dataclass(frozen=True)
class SymbolStats:
    """Per-symbol cleaning statistics written to the manifest."""

    symbol: str
    n_files: int
    n_raw_rows: int
    n_exact_duplicates: int
    n_conflicting_duplicates: int
    n_filled: int
    first_open_time: str
    last_open_time: str


def version_dir(clean_dir: Path, version: int = CLEANING_VERSION) -> Path:
    """Return the output directory for one cleaning version."""
    return clean_dir / f"v{version}"


def bars_path(clean_dir: Path, interval: str, version: int = CLEANING_VERSION) -> Path:
    """Return the path of the cleaned bars file."""
    return version_dir(clean_dir, version) / f"bars_{interval}.parquet"


def manifest_path(clean_dir: Path, version: int = CLEANING_VERSION) -> Path:
    """Return the path of the cleaning manifest."""
    return version_dir(clean_dir, version) / "manifest.json"


def parse_timestamps(raw: pd.Series) -> pd.Series:
    """Convert Binance integer timestamps (ms or µs, detected per value) to UTC datetimes."""
    values = raw.to_numpy(dtype=np.int64)
    micros = np.where(values >= MICROSECOND_THRESHOLD, values, values * 1000)
    return pd.Series(pd.to_datetime(micros, unit="us", utc=True), index=raw.index).astype(
        TIME_DTYPE
    )


def read_archive(path: Path) -> pd.DataFrame:
    """Read the CSV inside one kline archive into raw columns (tolerates an optional header)."""
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"{path.name}: expected one CSV, found {names}")
        text = zf.read(names[0]).decode()
    has_header = not text[:1].isdigit()
    frame = pd.read_csv(
        io.StringIO(text), header=0 if has_header else None, names=list(RAW_COLUMNS)
    )
    return frame


def _archives(raw_dir: Path, symbol: str, interval: str) -> list[tuple[Path, int]]:
    """Return ``(path, priority)`` for a symbol's archives; monthly (0) outranks daily (1)."""
    base = symbol_dir(raw_dir, symbol, interval)
    monthly = sorted((base / "monthly").glob("*.zip"))
    daily = sorted((base / "daily").glob("*.zip"))
    return [(p, 0) for p in monthly] + [(p, 1) for p in daily]


def clean_symbol(
    symbol: str, archives: list[tuple[Path, int]], bar: pd.Timedelta
) -> tuple[pd.DataFrame, SymbolStats]:
    """Clean all archives of one symbol into contract-conforming bars."""
    if not archives:
        raise FileNotFoundError(f"no raw archives for {symbol}")
    parts = []
    for path, priority in archives:
        part = read_archive(path)
        part["_priority"] = priority
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)
    raw["open_time"] = parse_timestamps(raw["open_time"])

    misaligned = raw["open_time"].dt.floor(bar) != raw["open_time"]
    if misaligned.any():
        raise ValueError(f"{symbol}: {int(misaligned.sum())} bars not aligned to {bar}")

    value_cols = [c for c in RAW_COLUMNS if c not in ("open_time", "close_time", "ignore")]
    n_raw = len(raw)
    exact = raw.duplicated(subset=["open_time", *value_cols])
    raw = raw[~exact]
    conflicting = raw.duplicated(subset=["open_time"], keep=False)
    n_conflicting = int(raw.loc[conflicting, "open_time"].nunique())
    raw = raw.sort_values(["open_time", "_priority"]).drop_duplicates("open_time", keep="first")

    grid = pd.date_range(raw["open_time"].iloc[0], raw["open_time"].iloc[-1], freq=bar)
    bars = raw.set_index("open_time").reindex(grid)
    filled = bars["close"].isna()
    bars["close"] = bars["close"].ffill()
    for col in ("open", "high", "low"):
        bars[col] = bars[col].fillna(bars["close"])
    for col in ("volume", "quote_volume", "taker_buy_base", "taker_buy_quote", "n_trades"):
        bars[col] = bars[col].fillna(0)

    out = bars.rename_axis("open_time").reset_index()
    out["open_time"] = out["open_time"].astype(TIME_DTYPE)
    out["symbol"] = symbol
    out["n_trades"] = out["n_trades"].astype(int)
    out["is_filled"] = filled.to_numpy()
    for col in ("open", "high", "low", "close", "volume", "quote_volume"):
        out[col] = out[col].astype(float)
    out["taker_buy_base"] = out["taker_buy_base"].astype(float)
    out["taker_buy_quote"] = out["taker_buy_quote"].astype(float)
    out = out[list(BAR_COLUMNS)]

    stats = SymbolStats(
        symbol=symbol,
        n_files=len(archives),
        n_raw_rows=n_raw,
        n_exact_duplicates=int(exact.sum()),
        n_conflicting_duplicates=n_conflicting,
        n_filled=int(filled.sum()),
        first_open_time=str(out["open_time"].iloc[0]),
        last_open_time=str(out["open_time"].iloc[-1]),
    )
    return out, stats


def clean(
    symbols: tuple[str, ...], interval: str, raw_dir: Path, clean_dir: Path, *, force: bool = False
) -> dict[str, Any]:
    """Clean every symbol, validate, and write bars plus manifest; return the manifest."""
    out_path = bars_path(clean_dir, interval)
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path} exists; pass force=True to rebuild this version")
    bar = pd.Timedelta(interval)
    frames, stats, sources = [], [], {}
    for symbol in symbols:
        archives = _archives(raw_dir, symbol, interval)
        frame, symbol_stats = clean_symbol(symbol, archives, bar)
        frames.append(frame)
        stats.append(symbol_stats)
        sources.update({p.name: sha256_file(p) for p, _ in archives})
    bars = validate_bars_schema(pd.concat(frames, ignore_index=True))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(out_path, index=False)
    output_hash = sha256_file(out_path)
    manifest = {
        "cleaning_version": CLEANING_VERSION,
        "data_version": f"v{CLEANING_VERSION}-{output_hash[:12]}",
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "interval": interval,
        "output_file": out_path.name,
        "output_sha256": output_hash,
        "n_rows": len(bars),
        "symbols": [asdict(s) for s in stats],
        "sources": dict(sorted(sources.items())),
    }
    manifest_path(clean_dir).write_text(json.dumps(manifest, indent=2))
    return manifest
