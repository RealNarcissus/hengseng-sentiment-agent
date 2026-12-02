"""yfinance bar mapping, validation, and upsert behaviour (no network)."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pytest

from hengseng_agent.ingestion import market
from hengseng_agent.ingestion.market import (
    bar_span_local,
    build_bar_rows,
    ingest_market,
)
from hengseng_agent.storage.db import init_db
from hengseng_agent.universe import ASSETS_BY_SYMBOL, ExchangeCode

UTC = timezone.utc
HKT = ZoneInfo("Asia/Hong_Kong")
KST = ZoneInfo("Asia/Seoul")
TENCENT = ASSETS_BY_SYMBOL["0700.HK"]
SAMSUNG = ASSETS_BY_SYMBOL["005930.KS"]


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def local(tz: ZoneInfo, *args: int) -> pd.Timestamp:
    return pd.Timestamp(datetime(*args, tzinfo=tz))


def make_frame(
    timestamps: list[pd.Timestamp],
    *,
    closes: list[float] | None = None,
    volumes: list[float | None] | None = None,
    ticker: str = "0700.HK",
    open_override: list[float] | None = None,
    high_override: list[float] | None = None,
    low_override: list[float] | None = None,
    close_override: list[float] | None = None,
) -> pd.DataFrame:
    """Build a frame shaped exactly like ``yfinance 1.8`` output."""
    count = len(timestamps)
    closes = closes or [100.0 + index for index in range(count)]
    volumes = volumes if volumes is not None else [1000.0] * count
    opens = open_override or list(closes)
    highs = high_override or [close + 1.0 for close in closes]
    lows = low_override or [close - 1.0 for close in closes]
    reported_close = close_override or list(closes)
    data = np.column_stack(
        [
            np.asarray(closes, dtype=float),
            np.asarray(reported_close, dtype=float),
            np.asarray(highs, dtype=float),
            np.asarray(lows, dtype=float),
            np.asarray(opens, dtype=float),
            np.asarray(volumes, dtype=float),
        ]
    )
    columns = pd.MultiIndex.from_product(
        [["Adj Close", "Close", "High", "Low", "Open", "Volume"], [ticker]]
    )
    return pd.DataFrame(data, index=pd.DatetimeIndex(timestamps), columns=columns)


@pytest.fixture
def conn(tmp_path: Path):
    connection = init_db(tmp_path / "hengseng.duckdb")
    yield connection
    connection.close()


@pytest.mark.parametrize(
    ("hour", "minute", "start", "end"),
    [
        (9, 30, utc(2026, 12, 2, 1, 30), utc(2026, 12, 2, 2, 30)),
        (10, 30, utc(2026, 12, 2, 2, 30), utc(2026, 12, 2, 3, 30)),
        # Pre-lunch closing bar: 30 minutes only.
        (11, 30, utc(2026, 12, 2, 3, 30), utc(2026, 12, 2, 4, 0)),
        # Yahoo's 12:30 bucket is the 13:00 afternoon open.
        (12, 30, utc(2026, 12, 2, 5, 0), utc(2026, 12, 2, 5, 30)),
        (13, 0, utc(2026, 12, 2, 5, 0), utc(2026, 12, 2, 5, 30)),
        (13, 30, utc(2026, 12, 2, 5, 30), utc(2026, 12, 2, 6, 30)),
        (14, 30, utc(2026, 12, 2, 6, 30), utc(2026, 12, 2, 7, 30)),
        # Closing auction runs to 16:10 HKT.
        (15, 30, utc(2026, 12, 2, 7, 30), utc(2026, 12, 2, 8, 10)),
    ],
)
def test_hkex_hourly_buckets_map_to_exact_utc_bounds(
    hour: int, minute: int, start: datetime, end: datetime
) -> None:
    span = bar_span_local(ExchangeCode.HKEX, 60, local(HKT, 2026, 12, 2, hour, minute))
    assert span.to_utc() == (start, end)


@pytest.mark.parametrize(
    ("hour", "start", "end"),
    [
        (9, utc(2026, 12, 2, 0, 0), utc(2026, 12, 2, 1, 0)),
        (12, utc(2026, 12, 2, 3, 0), utc(2026, 12, 2, 4, 0)),
        (14, utc(2026, 12, 2, 5, 0), utc(2026, 12, 2, 6, 0)),
        (15, utc(2026, 12, 2, 6, 0), utc(2026, 12, 2, 6, 30)),
    ],
)
def test_krx_hourly_buckets_map_to_exact_utc_bounds(
    hour: int, start: datetime, end: datetime
) -> None:
    span = bar_span_local(ExchangeCode.KRX, 60, local(KST, 2026, 12, 2, hour, 0))
    assert span.to_utc() == (start, end)


@pytest.mark.parametrize(
    ("exchange", "start", "end"),
    [
        (ExchangeCode.HKEX, utc(2026, 12, 2, 1, 30), utc(2026, 12, 2, 8, 10)),
        (ExchangeCode.KRX, utc(2026, 12, 2, 0, 0), utc(2026, 12, 2, 6, 30)),
    ],
)
def test_daily_bars_map_to_session_open_and_close(
    exchange: ExchangeCode, start: datetime, end: datetime
) -> None:
    # Yahoo daily bars are naive local calendar dates.
    span = bar_span_local(exchange, 1440, pd.Timestamp("2026-12-02"))
    assert span.to_utc() == (start, end)


def test_unknown_hourly_bucket_raises() -> None:
    with pytest.raises(ValueError, match="Unexpected 60m bucket"):
        bar_span_local(ExchangeCode.HKEX, 60, local(HKT, 2026, 12, 2, 9, 0))


def test_hkex_hourly_frame_maps_every_bucket(conn: duckdb.DuckDBPyConnection) -> None:
    buckets = [(9, 30), (10, 30), (11, 30), (12, 30), (13, 30), (14, 30), (15, 30)]
    frame = make_frame(
        [local(HKT, 2026, 12, 2, hour, minute) for hour, minute in buckets],
        closes=[350.0] * len(buckets),
    )
    rows = build_bar_rows(
        TENCENT,
        60,
        frame,
        as_of_utc="2026-12-03T00:00:00Z",
        ingested_at="2026-12-03T00:00:00Z",
    ).rows
    assert len(rows) == 7
    starts = [row["bar_start_utc"] for row in rows]
    ends = [row["bar_end_utc"] for row in rows]
    assert starts == [
        utc(2026, 12, 2, 1, 30),
        utc(2026, 12, 2, 2, 30),
        utc(2026, 12, 2, 3, 30),
        utc(2026, 12, 2, 5, 0),
        utc(2026, 12, 2, 5, 30),
        utc(2026, 12, 2, 6, 30),
        utc(2026, 12, 2, 7, 30),
    ]
    assert ends == [
        utc(2026, 12, 2, 2, 30),
        utc(2026, 12, 2, 3, 30),
        utc(2026, 12, 2, 4, 0),
        utc(2026, 12, 2, 5, 30),
        utc(2026, 12, 2, 6, 30),
        utc(2026, 12, 2, 7, 30),
        utc(2026, 12, 2, 8, 10),
    ]
    assert all(row["interval_minutes"] == 60 for row in rows)
    assert all(row["symbol"] == "0700.HK" for row in rows)


def test_krx_hourly_frame_maps_every_bucket() -> None:
    hours = list(range(9, 15)) + [15]
    frame = make_frame(
        [local(KST, 2026, 12, 2, hour, 0) for hour in hours],
        closes=[193_000.0] * len(hours),
        ticker="005930.KS",
    )
    rows = build_bar_rows(
        SAMSUNG,
        60,
        frame,
        as_of_utc="2026-12-03T00:00:00Z",
        ingested_at="2026-12-03T00:00:00Z",
    ).rows
    assert len(rows) == 7
    assert rows[-1]["bar_start_utc"] == utc(2026, 12, 2, 6, 0)
    assert rows[-1]["bar_end_utc"] == utc(2026, 12, 2, 6, 30)


def test_active_bar_ending_after_as_of_is_excluded() -> None:
    frame = make_frame(
        [
            local(HKT, 2026, 12, 2, 9, 30),
            local(HKT, 2026, 12, 2, 10, 30),
            local(HKT, 2026, 12, 2, 13, 30),
        ],
        closes=[350.0, 351.0, 352.0],
    )
    # 05:00 UTC: the 13:30 HKT bar closes at 05:30 UTC and is still forming.
    rows = build_bar_rows(
        TENCENT,
        60,
        frame,
        as_of_utc="2026-12-02T05:00:00Z",
        ingested_at="2026-12-02T05:00:00Z",
    ).rows
    assert [row["bar_start_utc"] for row in rows] == [
        utc(2026, 12, 2, 1, 30),
        utc(2026, 12, 2, 2, 30),
    ]


def test_closed_hourly_bar_with_nan_close_raises() -> None:
    frame = make_frame(
        [local(HKT, 2026, 12, 2, 9, 30), local(HKT, 2026, 12, 2, 10, 30)],
        closes=[350.0, 351.0],
        close_override=[350.0, np.nan],
    )
    with pytest.raises(RuntimeError, match="missing close"):
        build_bar_rows(
            TENCENT,
            60,
            frame,
            as_of_utc="2026-12-03T00:00:00Z",
            ingested_at="2026-12-03T00:00:00Z",
        )


def test_single_trailing_daily_nan_close_is_reported_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    frame = make_frame(
        [pd.Timestamp("2026-11-28"), pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")],
        closes=[348.0, 349.0, 350.0],
        close_override=[348.0, 349.0, np.nan],
    )
    with caplog.at_level(logging.WARNING, logger=market.__name__):
        batch = build_bar_rows(
            TENCENT,
            1440,
            frame,
            as_of_utc="2026-12-02T18:00:00Z",
            ingested_at="2026-12-02T18:00:00Z",
        )
    assert [row["bar_start_utc"] for row in batch.rows] == [
        utc(2026, 11, 28, 1, 30),
        utc(2026, 12, 1, 1, 30),
    ]
    assert len(batch.skipped_bars) == 1
    skipped = batch.skipped_bars[0]
    assert skipped.interval == "1d"
    assert skipped.bar_start_utc == utc(2026, 12, 2, 1, 30)
    assert skipped.bar_end_utc == utc(2026, 12, 2, 8, 10)
    assert "missing close" in skipped.reason
    assert any(
        "skipping trailing closed 1d bar" in record.message
        for record in caplog.records
        if record.levelno == logging.WARNING
    )


def test_two_trailing_daily_nan_closes_raise() -> None:
    frame = make_frame(
        [pd.Timestamp("2026-11-28"), pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")],
        closes=[348.0, 349.0, 350.0],
        close_override=[348.0, np.nan, np.nan],
    )
    with pytest.raises(RuntimeError, match="2 trailing closed daily bars"):
        build_bar_rows(
            TENCENT,
            1440,
            frame,
            as_of_utc="2026-12-02T18:00:00Z",
            ingested_at="2026-12-02T18:00:00Z",
        )


def test_duplicate_bar_window_with_conflicting_values_raises() -> None:
    # The 12:30 and 13:00 HKEX aliases map to the same 13:00-13:30 window.
    frame = make_frame(
        [local(HKT, 2026, 12, 2, 12, 30), local(HKT, 2026, 12, 2, 13, 0)],
        closes=[350.0, 351.0],
    )
    with pytest.raises(RuntimeError, match="conflicting"):
        build_bar_rows(
            TENCENT,
            60,
            frame,
            as_of_utc="2026-12-03T00:00:00Z",
            ingested_at="2026-12-03T00:00:00Z",
        )


def test_duplicate_bar_window_with_identical_values_is_collapsed() -> None:
    frame = make_frame(
        [local(HKT, 2026, 12, 2, 12, 30), local(HKT, 2026, 12, 2, 13, 0)],
        closes=[350.0, 350.0],
    )
    batch = build_bar_rows(
        TENCENT,
        60,
        frame,
        as_of_utc="2026-12-03T00:00:00Z",
        ingested_at="2026-12-03T00:00:00Z",
    )
    assert len(batch.rows) == 1
    assert batch.rows[0]["bar_start_utc"] == utc(2026, 12, 2, 5, 0)
    assert batch.skipped_bars == ()


def test_raw_duplicate_timestamps_with_conflicting_values_raise() -> None:
    frame = make_frame(
        [local(HKT, 2026, 12, 2, 10, 30), local(HKT, 2026, 12, 2, 10, 30)],
        closes=[350.0, 999.0],
    )
    with pytest.raises(RuntimeError, match="conflicting"):
        build_bar_rows(
            TENCENT,
            60,
            frame,
            as_of_utc="2026-12-03T00:00:00Z",
            ingested_at="2026-12-03T00:00:00Z",
        )


def test_raw_duplicate_timestamps_with_identical_values_collapse() -> None:
    frame = make_frame(
        [local(HKT, 2026, 12, 2, 10, 30), local(HKT, 2026, 12, 2, 10, 30)],
        closes=[350.0, 350.0],
    )
    batch = build_bar_rows(
        TENCENT,
        60,
        frame,
        as_of_utc="2026-12-03T00:00:00Z",
        ingested_at="2026-12-03T00:00:00Z",
    )
    assert len(batch.rows) == 1
    assert batch.rows[0]["close"] == 350.0


def test_all_nan_trailing_daily_bar_raises_instead_of_skipping() -> None:
    frame = make_frame(
        [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")],
        closes=[349.0, np.nan],
        open_override=[348.0, np.nan],
        high_override=[350.0, np.nan],
        low_override=[347.0, np.nan],
    )
    with pytest.raises(RuntimeError, match="missing open"):
        build_bar_rows(
            TENCENT,
            1440,
            frame,
            as_of_utc="2026-12-02T18:00:00Z",
            ingested_at="2026-12-02T18:00:00Z",
        )


def test_closed_historical_nan_close_raises() -> None:
    frame = make_frame(
        [pd.Timestamp("2026-11-28"), pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")],
        closes=[348.0, 349.0, 350.0],
        close_override=[348.0, np.nan, 350.0],
    )
    with pytest.raises(RuntimeError, match="missing close"):
        build_bar_rows(
            TENCENT,
            1440,
            frame,
            as_of_utc="2026-12-02T18:00:00Z",
            ingested_at="2026-12-02T18:00:00Z",
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"close_override": [0.0]}, "non-positive close"),
        ({"close_override": [-5.0]}, "non-positive close"),
        ({"high_override": [99.0]}, "violates OHLC bounds"),
        ({"low_override": [101.0]}, "violates OHLC bounds"),
    ],
)
def test_corrupt_closed_bar_raises(overrides: dict, message: str) -> None:
    frame = make_frame(
        [local(HKT, 2026, 12, 2, 9, 30)],
        closes=[100.0],
        **overrides,
    )
    with pytest.raises(RuntimeError, match=message):
        build_bar_rows(
            TENCENT,
            60,
            frame,
            as_of_utc="2026-12-03T00:00:00Z",
            ingested_at="2026-12-03T00:00:00Z",
        )


def test_high_below_low_raises() -> None:
    frame = make_frame(
        [local(HKT, 2026, 12, 2, 9, 30)],
        closes=[100.0],
        high_override=[90.0],
        low_override=[110.0],
    )
    with pytest.raises(RuntimeError, match="high 90.0 below low 110.0"):
        build_bar_rows(
            TENCENT,
            60,
            frame,
            as_of_utc="2026-12-03T00:00:00Z",
            ingested_at="2026-12-03T00:00:00Z",
        )


def test_float64_volume_is_normalized_to_int_and_nan_to_none() -> None:
    frame = make_frame(
        [local(HKT, 2026, 12, 2, 9, 30), local(HKT, 2026, 12, 2, 10, 30)],
        closes=[350.0, 351.0],
        volumes=[35_593_034.0, np.nan],
    )
    rows = build_bar_rows(
        TENCENT,
        60,
        frame,
        as_of_utc="2026-12-03T00:00:00Z",
        ingested_at="2026-12-03T00:00:00Z",
    ).rows
    assert rows[0]["volume"] == 35_593_034
    assert isinstance(rows[0]["volume"], int)
    assert rows[1]["volume"] is None


@pytest.mark.parametrize("frame", [pd.DataFrame(), None])
def test_empty_frame_raises(frame: pd.DataFrame | None) -> None:
    with pytest.raises(RuntimeError, match="no rows"):
        build_bar_rows(
            TENCENT,
            60,
            frame,  # type: ignore[arg-type]
            as_of_utc="2026-12-03T00:00:00Z",
        )


def test_empty_download_raises_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(market, "fetch_frame", lambda symbol, interval: pd.DataFrame())
    conn = init_db(":memory:")
    try:
        with pytest.raises(RuntimeError, match="no rows"):
            market.ingest_symbol(conn, "0700.HK", as_of_utc="2026-12-03T00:00:00Z")
    finally:
        conn.close()


def test_ingest_is_idempotent_and_sets_utc_ingested_at(
    conn: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    timestamps = [local(HKT, 2026, 12, 2, hour, 30) for hour in (9, 10, 11, 12, 13, 14, 15)]

    def fake_fetch(symbol: str, interval: str) -> pd.DataFrame:
        if interval == "1h":
            return make_frame(timestamps, closes=[350.0] * len(timestamps), ticker=symbol)
        return make_frame(
            [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")],
            closes=[348.0, 350.0],
            ticker=symbol,
        )

    monkeypatch.setattr(market, "fetch_frame", fake_fetch)
    before = datetime.now(UTC)
    first = ingest_market(conn, symbols=["0700.HK"], as_of_utc="2026-12-03T00:00:00Z")
    second = ingest_market(conn, symbols=["0700.HK"], as_of_utc="2026-12-03T00:00:00Z")

    assert first["0700.HK"].written == {"1h": 7, "1d": 2}
    assert first["0700.HK"].skipped_bars == ()
    assert second["0700.HK"].written == first["0700.HK"].written
    assert conn.execute("SELECT count(*) FROM ohlcv_bars").fetchone()[0] == 9

    stored = conn.execute(
        "SELECT ingested_at, bar_start_utc FROM ohlcv_bars "
        "WHERE interval_minutes = 1440 ORDER BY bar_start_utc LIMIT 1"
    ).fetchone()
    assert stored[0].tzinfo is not None
    assert abs((stored[0] - before).total_seconds()) < 60
    assert stored[1] == utc(2026, 12, 1, 1, 30)

    null_volumes = conn.execute(
        "SELECT count(*) FROM ohlcv_bars WHERE volume IS NULL"
    ).fetchone()[0]
    assert null_volumes == 0


def test_ingest_reports_a_skipped_trailing_daily_bar(
    conn: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    timestamps = [local(HKT, 2026, 12, 2, hour, 30) for hour in (9, 10)]

    def fake_fetch(symbol: str, interval: str) -> pd.DataFrame:
        if interval == "1h":
            return make_frame(timestamps, closes=[350.0, 351.0], ticker=symbol)
        return make_frame(
            [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")],
            closes=[348.0, 350.0],
            close_override=[348.0, np.nan],
            ticker=symbol,
        )

    monkeypatch.setattr(market, "fetch_frame", fake_fetch)
    result = ingest_market(
        conn, symbols=["0700.HK"], as_of_utc="2026-12-02T18:00:00Z"
    )["0700.HK"]
    assert result.written == {"1h": 2, "1d": 1}
    assert len(result.skipped_bars) == 1
    assert result.skipped_bars[0].interval == "1d"
    assert result.skipped_bars[0].bar_start_utc == utc(2026, 12, 2, 1, 30)


def test_daily_rows_never_store_naive_midnight(conn: duckdb.DuckDBPyConnection) -> None:
    frame = make_frame([pd.Timestamp("2026-12-01")], closes=[348.0])
    rows = build_bar_rows(
        TENCENT,
        1440,
        frame,
        as_of_utc="2026-12-03T00:00:00Z",
        ingested_at="2026-12-03T00:00:00Z",
    ).rows
    assert rows[0]["bar_start_utc"] == utc(2026, 12, 1, 1, 30)
    assert rows[0]["bar_start_utc"] != datetime(2026, 12, 1, tzinfo=UTC)
    assert rows[0]["bar_end_utc"] == utc(2026, 12, 1, 8, 10)


def test_as_of_is_inclusive_of_a_bar_ending_exactly_there() -> None:
    frame = make_frame([local(HKT, 2026, 12, 2, 9, 30)], closes=[350.0])
    rows = build_bar_rows(
        TENCENT,
        60,
        frame,
        as_of_utc="2026-12-02T02:30:00Z",
        ingested_at="2026-12-02T02:30:00Z",
    ).rows
    assert len(rows) == 1
    assert rows[0]["bar_end_utc"] == utc(2026, 12, 2, 2, 30)


def test_naive_as_of_is_rejected() -> None:
    frame = make_frame([local(HKT, 2026, 12, 2, 9, 30)], closes=[350.0])
    with pytest.raises(ValueError, match="Naive"):
        build_bar_rows(TENCENT, 60, frame, as_of_utc=datetime(2026, 12, 2, 5, 0))
