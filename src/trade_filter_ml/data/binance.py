"""Download Binance spot kline archives from data.binance.vision, verified by published checksums.

Raw archives are stored unchanged under ``<raw_dir>/binance/spot/klines/<SYMBOL>/<interval>/``.
Downloads are idempotent: a file that is present and matches its checksum is never fetched again.
Months before a symbol's listing return 404 and are reported as unavailable, not as errors. The
current, incomplete month has no monthly archive yet, so recent months fall back to daily archives.
"""

import hashlib
import logging
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd

log = logging.getLogger(__name__)

BASE_URL = "https://data.binance.vision/data/spot"
DAILY_FALLBACK_WINDOW = pd.Timedelta(days=45)
RETRIES = 3

Status = Literal["downloaded", "cached", "unavailable"]


class ChecksumError(RuntimeError):
    """Raised when a downloaded archive does not match its published SHA-256 checksum."""


@dataclass(frozen=True)
class KlineFile:
    """One kline archive on data.binance.vision (a month or a day of one symbol)."""

    symbol: str
    interval: str
    frequency: Literal["monthly", "daily"]
    key: str  # "YYYY-MM" for monthly, "YYYY-MM-DD" for daily

    @property
    def filename(self) -> str:
        """Return the archive file name, e.g. ``BTCUSDT-1h-2024-12.zip``."""
        return f"{self.symbol}-{self.interval}-{self.key}.zip"

    @property
    def url(self) -> str:
        """Return the archive URL."""
        return f"{BASE_URL}/{self.frequency}/klines/{self.symbol}/{self.interval}/{self.filename}"

    def local_path(self, raw_dir: Path) -> Path:
        """Return where the archive is stored under ``raw_dir``."""
        return symbol_dir(raw_dir, self.symbol, self.interval) / self.frequency / self.filename


@dataclass(frozen=True)
class FetchResult:
    """Outcome of fetching one archive."""

    file: KlineFile
    status: Status


@dataclass
class DownloadReport:
    """Summary of a download run."""

    results: list[FetchResult] = field(default_factory=list)

    def count(self, status: Status) -> int:
        """Return how many archives ended with ``status``."""
        return sum(r.status == status for r in self.results)

    def unavailable(self) -> list[KlineFile]:
        """Return the archives that do not exist on the server."""
        return [r.file for r in self.results if r.status == "unavailable"]


def symbol_dir(raw_dir: Path, symbol: str, interval: str) -> Path:
    """Return the raw directory for one symbol and interval."""
    return raw_dir / "binance" / "spot" / "klines" / symbol / interval


def month_starts(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """Return the first instant of every calendar month overlapping ``[start, end)``."""
    first = start.tz_convert("UTC").normalize().replace(day=1)
    months = pd.date_range(first, end, freq="MS", inclusive="left")
    return list(months)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksum(text: str) -> str:
    """Extract the hex digest from a ``.CHECKSUM`` file (``<sha256>  <filename>``)."""
    digest = text.strip().split()[0].lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ChecksumError(f"malformed checksum file: {text!r}")
    return digest


def is_verified(path: Path) -> bool:
    """Return whether an archive and its checksum file exist locally and agree."""
    checksum = path.with_name(path.name + ".CHECKSUM")
    if not (path.exists() and checksum.exists()):
        return False
    return sha256_file(path) == parse_checksum(checksum.read_text())


def _get(client: httpx.Client, url: str) -> httpx.Response | None:
    """GET ``url`` with retries on transient errors; return ``None`` on 404."""
    for attempt in range(RETRIES):
        try:
            response = client.get(url)
        except httpx.TransportError:
            if attempt == RETRIES - 1:
                raise
        else:
            if response.status_code == 404:
                return None
            if response.status_code < 500:
                response.raise_for_status()
                return response
            if attempt == RETRIES - 1:
                response.raise_for_status()
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch(client: httpx.Client, file: KlineFile, raw_dir: Path) -> FetchResult:
    """Fetch one archive and its checksum, verify, and store both; skip if already verified."""
    path = file.local_path(raw_dir)
    if is_verified(path):
        return FetchResult(file, "cached")
    checksum = _get(client, file.url + ".CHECKSUM")
    if checksum is None:
        return FetchResult(file, "unavailable")
    archive = _get(client, file.url)
    if archive is None:
        return FetchResult(file, "unavailable")
    expected = parse_checksum(checksum.text)
    actual = hashlib.sha256(archive.content).hexdigest()
    if actual != expected:
        raise ChecksumError(f"{file.filename}: expected {expected}, got {actual}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(archive.content)
    tmp.replace(path)
    path.with_name(path.name + ".CHECKSUM").write_text(checksum.text)
    return FetchResult(file, "downloaded")


def daily_files(
    symbol: str, interval: str, month: pd.Timestamp, end: pd.Timestamp
) -> list[KlineFile]:
    """Return daily archives covering ``month`` up to ``end`` (exclusive) and yesterday at most."""
    yesterday = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)
    month_end = month + pd.offsets.MonthBegin(1)
    last = min(end, month_end, yesterday + pd.Timedelta(days=1))
    days = pd.date_range(month, last, freq="D", inclusive="left")
    return [KlineFile(symbol, interval, "daily", d.strftime("%Y-%m-%d")) for d in days]


def download(
    symbols: Iterable[str],
    interval: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    raw_dir: Path,
    max_workers: int = 8,
    client: httpx.Client | None = None,
) -> DownloadReport:
    """Download monthly archives for ``symbols`` over ``[start, end)``, with daily fallback."""
    monthly = [
        KlineFile(s, interval, "monthly", m.strftime("%Y-%m"))
        for s in symbols
        for m in month_starts(start, end)
    ]
    own_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(lambda f: fetch(http, f, raw_dir), monthly))
            now = pd.Timestamp.now(tz="UTC")
            fallback = [
                d
                for r in results
                if r.status == "unavailable"
                and now - pd.Timestamp(r.file.key + "-01", tz="UTC") < DAILY_FALLBACK_WINDOW
                for d in daily_files(
                    r.file.symbol, interval, pd.Timestamp(r.file.key, tz="UTC"), end
                )
            ]
            results += list(pool.map(lambda f: fetch(http, f, raw_dir), fallback))
    finally:
        if own_client:
            http.close()
    report = DownloadReport(results)
    log.info(
        "downloaded=%d cached=%d unavailable=%d",
        report.count("downloaded"),
        report.count("cached"),
        report.count("unavailable"),
    )
    return report
