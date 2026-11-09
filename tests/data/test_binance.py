"""Tests for the Binance archive downloader, using a mocked HTTP transport."""

import hashlib
from pathlib import Path

import httpx
import pandas as pd
import pytest

from tests.helpers import kline_row, zip_bytes
from trade_filter_ml.data import binance
from trade_filter_ml.data.binance import ChecksumError, KlineFile, download, fetch, month_starts


def serve(files: dict[str, bytes], requests: list[str]) -> httpx.Client:
    """Return a client serving ``files`` (by URL path suffix) and their checksums; else 404."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Answer one request from the in-memory file table."""
        requests.append(request.url.path)
        name = request.url.path.rsplit("/", 1)[-1]
        if name.endswith(".CHECKSUM"):
            data = files.get(name.removesuffix(".CHECKSUM"))
            if data is None:
                return httpx.Response(404)
            return httpx.Response(200, text=f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        if name in files:
            return httpx.Response(200, content=files[name])
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def month_archive(symbol: str, key: str) -> bytes:
    """Return a small valid archive for one symbol-month."""
    start = int(pd.Timestamp(key + "-01", tz="UTC").timestamp() * 1000)
    return zip_bytes(f"{symbol}-1h-{key}.csv", [kline_row(start)])


def test_kline_file_url_and_path(tmp_path: Path) -> None:
    """Archive URLs and local paths follow the data.binance.vision layout."""
    f = KlineFile("BTCUSDT", "1h", "monthly", "2024-12")
    assert f.url == (
        "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2024-12.zip"
    )
    assert f.local_path(tmp_path).relative_to(tmp_path) == Path(
        "binance/spot/klines/BTCUSDT/1h/monthly/BTCUSDT-1h-2024-12.zip"
    )


def test_month_starts_covers_half_open_range() -> None:
    """Months overlapping ``[start, end)`` are listed; the end month is excluded."""
    months = month_starts(pd.Timestamp("2020-08-15", tz="UTC"), pd.Timestamp("2020-11-01", tz="UTC"))
    assert [m.strftime("%Y-%m") for m in months] == ["2020-08", "2020-09", "2020-10"]


def test_fetch_downloads_then_uses_cache(tmp_path: Path) -> None:
    """A verified archive is written once; a second fetch makes no requests."""
    f = KlineFile("BTCUSDT", "1h", "monthly", "2024-12")
    requests: list[str] = []
    client = serve({f.filename: month_archive("BTCUSDT", "2024-12")}, requests)
    assert fetch(client, f, tmp_path).status == "downloaded"
    assert f.local_path(tmp_path).exists()
    n = len(requests)
    assert fetch(client, f, tmp_path).status == "cached"
    assert len(requests) == n


def test_fetch_missing_month_is_unavailable(tmp_path: Path) -> None:
    """A 404 (e.g. before listing) is reported as unavailable, not raised."""
    f = KlineFile("SOLUSDT", "1h", "monthly", "2020-07")
    assert fetch(serve({}, []), f, tmp_path).status == "unavailable"


def test_fetch_rejects_checksum_mismatch(tmp_path: Path) -> None:
    """A corrupted archive raises and nothing is written."""
    f = KlineFile("BTCUSDT", "1h", "monthly", "2024-12")

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve a checksum that does not match the archive."""
        if request.url.path.endswith(".CHECKSUM"):
            return httpx.Response(200, text="0" * 64 + "  x.zip\n")
        return httpx.Response(200, content=b"corrupted")

    with pytest.raises(ChecksumError):
        fetch(httpx.Client(transport=httpx.MockTransport(handler)), f, tmp_path)
    assert not f.local_path(tmp_path).exists()


def test_download_skips_pre_listing_months(tmp_path: Path) -> None:
    """Months before a symbol's first archive are unavailable; the rest download."""
    files = {
        f"SOLUSDT-1h-{k}.zip": month_archive("SOLUSDT", k) for k in ("2020-08", "2020-09")
    }
    report = download(
        ["SOLUSDT"],
        "1h",
        pd.Timestamp("2020-07-01", tz="UTC"),
        pd.Timestamp("2020-10-01", tz="UTC"),
        tmp_path,
        client=serve(files, []),
    )
    assert report.count("downloaded") == 2
    assert [f.key for f in report.unavailable()] == ["2020-07"]


def test_recent_missing_month_falls_back_to_daily(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a recent monthly archive is missing, its daily archives are fetched instead."""
    monkeypatch.setattr(binance, "DAILY_FALLBACK_WINDOW", pd.Timedelta(days=365 * 100))
    days = pd.date_range("2020-08-01", "2020-08-03", freq="D", tz="UTC")
    files = {
        f"BTCUSDT-1h-{d:%Y-%m-%d}.zip": zip_bytes(
            "x.csv", [kline_row(int(d.timestamp() * 1000))]
        )
        for d in days
    }
    report = download(
        ["BTCUSDT"],
        "1h",
        pd.Timestamp("2020-08-01", tz="UTC"),
        pd.Timestamp("2020-08-04", tz="UTC"),
        tmp_path,
        client=serve(files, []),
    )
    daily = [r.file.key for r in report.results if r.status == "downloaded"]
    assert daily == ["2020-08-01", "2020-08-02", "2020-08-03"]


@pytest.mark.network
def test_real_checksum_is_reachable() -> None:
    """The live server publishes a checksum for a known archive (run with ``-m network``)."""
    f = KlineFile("BTCUSDT", "1h", "monthly", "2024-12")
    response = httpx.get(f.url + ".CHECKSUM", timeout=30)
    assert response.status_code == 200
    assert len(binance.parse_checksum(response.text)) == 64
