"""Causality, alignment and schema tests for the Slice 4 feature matrix."""

from __future__ import annotations

import math
import os
import time as time_module
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pytest

from hengseng_agent.ingestion import market
from hengseng_agent.ingestion.market import bar_span_local
from hengseng_agent.modeling.features import (
    FEATURE_COLUMNS,
    FEATURE_STAGES,
    _HOURLY_SPANS,
    aligned_sentiment_window_start,
    build_feature_matrix,
    next_target_bar_bounds,
)
from hengseng_agent.storage.db import init_db
from hengseng_agent.storage.writers import upsert_rows
from hengseng_agent.universe import ExchangeCode

UTC = timezone.utc
HKEX_BUCKETS: tuple[tuple[int, int], ...] = (
    (9, 30),
    (10, 30),
    (11, 30),
    (13, 0),
    (13, 30),
    (14, 30),
    (15, 30),
)
KRX_BUCKETS: tuple[tuple[int, int], ...] = tuple((hour, 0) for hour in range(9, 15))
BUCKETS = {ExchangeCode.HKEX: HKEX_BUCKETS, ExchangeCode.KRX: KRX_BUCKETS}
LOCAL_TZ = {
    ExchangeCode.HKEX: ZoneInfo("Asia/Hong_Kong"),
    ExchangeCode.KRX: ZoneInfo("Asia/Seoul"),
}


@pytest.fixture()
def conn(tmp_path: Path) -> duckdb.DuckDBPyConnection:
    connection = init_db(tmp_path / "features.duckdb")
    try:
        yield connection
    finally:
        connection.close()


def _trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _windows(exchange: ExchangeCode, trading_date: date) -> list[tuple[datetime, datetime]]:
    tz = LOCAL_TZ[exchange]
    result: list[tuple[datetime, datetime]] = []
    for hour, minute in BUCKETS[exchange]:
        span = bar_span_local(
            exchange, 60, datetime.combine(trading_date, time(hour, minute), tzinfo=tz)
        )
        result.append(span.to_utc())
    return result


def _price(index: int, base_price: float, drift: float = 0.0008) -> float:
    return base_price * math.exp(drift * index + 0.004 * math.sin(index / 3.0))


def insert_bars(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    exchange: ExchangeCode,
    start_date: date,
    days: int,
    *,
    base_price: float = 100.0,
    index_offset: int = 0,
) -> datetime:
    """Insert deterministic hourly and daily bars; return the last hourly close."""
    hourly: list[dict[str, object]] = []
    daily: list[dict[str, object]] = []
    index = index_offset
    last_end: datetime | None = None
    for trading_date in _trading_days(start_date, days):
        day_closes: list[float] = []
        for start_utc, end_utc in _windows(exchange, trading_date):
            close = _price(index, base_price)
            hourly.append(
                {
                    "bar_start_utc": start_utc,
                    "bar_end_utc": end_utc,
                    "open": close * 0.999,
                    "high": close * 1.004,
                    "low": close * 0.996,
                    "close": close,
                    "volume": 1_000 + index,
                }
            )
            day_closes.append(close)
            last_end = end_utc
            index += 1
        daily_close = day_closes[-1]
        span = bar_span_local(
            exchange, 1440, datetime.combine(trading_date, time(0, 0))
        )
        daily_start, daily_end = span.to_utc()
        daily.append(
            {
                "bar_start_utc": daily_start,
                "bar_end_utc": daily_end,
                "open": daily_close * 0.998,
                "high": daily_close * 1.006,
                "low": daily_close * 0.993,
                "close": daily_close,
                "volume": 50_000,
            }
        )
    ingested_at = datetime.now(UTC)
    for interval_minutes, bars in ((60, hourly), (1440, daily)):
        rows = [
            {
                "symbol": symbol,
                "exchange": exchange.value,
                "interval_minutes": interval_minutes,
                "source": "test",
                "ingested_at": ingested_at,
                **bar,
            }
            for bar in bars
        ]
        upsert_rows(conn, "ohlcv_bars", rows)
    assert last_end is not None
    return last_end


def insert_signal(
    conn: duckdb.DuckDBPyConnection,
    *,
    signal_id: str,
    symbol: str,
    exchange: ExchangeCode,
    published_at: datetime,
    sentiment_score: float,
    direction: str,
    conviction: float = 0.8,
    relevance: float = 0.9,
    source: str = "lihkg",
    crowd_price_level: float | None = None,
    is_sarcastic: bool = False,
) -> None:
    upsert_rows(
        conn,
        "extracted_signals",
        [
            {
                "signal_id": signal_id,
                "source": source,
                "source_item_id": f"item-{signal_id}",
                "symbol": symbol,
                "exchange": exchange.value,
                "sentiment_score": sentiment_score,
                "direction": direction,
                "conviction": conviction,
                "relevance_confidence": relevance,
                "crowd_price_level": crowd_price_level,
                "is_sarcastic": is_sarcastic,
                "prompt_version": "v1",
                "published_at": published_at,
                "extracted_at": published_at + timedelta(minutes=1),
            }
        ],
    )


def test_next_target_bar_bounds_matches_the_ingestion_grid() -> None:
    # Runtime grids must never drift from the buckets market.py stores. The KRX
    # 15:00-15:30 tail is the one documented exception: Yahoo's 1h feed never
    # publishes it, so it cannot be a stored bar or a forecasting target.
    for exchange, spans in market._HOURLY_SPANS.items():  # noqa: SLF001
        expected = {
            key: value
            for key, value in spans.items()
            if not (exchange is ExchangeCode.KRX and key == (15, 0))
        }
        assert _HOURLY_SPANS[exchange] == expected

    assert next_target_bar_bounds(
        ExchangeCode.HKEX, "2026-12-03T02:30:00Z"
    ) == (
        datetime(2026, 12, 3, 2, 30, tzinfo=UTC),
        datetime(2026, 12, 3, 3, 30, tzinfo=UTC),
    )
    # HKEX lunch break: 11:30-12:00 HKT closes at 04:00Z, next bar opens 05:00Z.
    assert next_target_bar_bounds("HKEX", "2026-12-03T04:00:00Z") == (
        datetime(2026, 12, 3, 5, 0, tzinfo=UTC),
        datetime(2026, 12, 3, 5, 30, tzinfo=UTC),
    )
    # Friday close -> Monday 09:30 HKT open.
    assert next_target_bar_bounds("HKEX", "2026-12-04T08:10:00Z") == (
        datetime(2026, 12, 7, 1, 30, tzinfo=UTC),
        datetime(2026, 12, 7, 2, 30, tzinfo=UTC),
    )
    # Friday KRX close -> Monday 09:00 KST open.
    assert next_target_bar_bounds("KRX", "2026-12-04T06:00:00Z") == (
        datetime(2026, 12, 7, 0, 0, tzinfo=UTC),
        datetime(2026, 12, 7, 1, 0, tzinfo=UTC),
    )
    with pytest.raises(ValueError, match="Unknown exchange code"):
        next_target_bar_bounds("NYSE", "2026-12-03T02:30:00Z")


def test_aligned_sentiment_window_start_uses_the_first_later_close() -> None:
    closes = pd.Series(
        pd.to_datetime(
            [
                "2026-11-23T00:00:00Z",
                "2026-11-23T01:00:00Z",
                "2026-11-23T02:30:00Z",
            ],
            utc=True,
        )
    )
    start = aligned_sentiment_window_start("2026-11-23T00:30:00Z", closes)
    assert start == datetime(2026, 11, 23, 1, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="No hourly bar closes"):
        aligned_sentiment_window_start("2026-12-31T00:00:00Z", closes)


def test_feature_stages_are_cumulative() -> None:
    assert FEATURE_STAGES == (
        "price_tech",
        "sr_enhanced",
        "sentiment",
        "interaction",
    )
    for previous, current in zip(FEATURE_STAGES, FEATURE_STAGES[1:]):
        assert FEATURE_COLUMNS[previous] == FEATURE_COLUMNS[current][
            : len(FEATURE_COLUMNS[previous])
        ]
    assert len(FEATURE_COLUMNS["price_tech"]) == 19
    assert len(FEATURE_COLUMNS["sr_enhanced"]) == 31
    assert len(FEATURE_COLUMNS["sentiment"]) == 47
    assert len(FEATURE_COLUMNS["interaction"]) == 53


def test_matrix_has_one_chronological_row_per_closed_bar(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    last_end = insert_bars(
        conn, "0700.HK", ExchangeCode.HKEX, date(2026, 11, 2), 12
    )
    features = build_feature_matrix(
        conn, as_of_utc=last_end, symbols=("0700.HK",)
    )
    assert len(features) == 12 * len(HKEX_BUCKETS)
    assert features["bar_start_utc"].is_monotonic_increasing
    assert (features["as_of_close_utc"] == features["bar_end_utc"]).all()
    assert features["is_hkex"].eq(1.0).all()
    assert features["session_progress"].between(0.0, 1.0).all()
    assert set(features["symbol"]) == {"0700.HK"}

    interior = features.iloc[:-1]
    next_close = features["close"].shift(-1).iloc[:-1]
    expected = np.log(next_close / interior["close"])
    np.testing.assert_allclose(
        interior["target_log_return"].to_numpy(), expected.to_numpy(), rtol=1e-12
    )
    assert (interior["target_bar_open_utc"].to_numpy() == features["bar_start_utc"].to_numpy()[1:]).all()
    assert (interior["target_bar_close_utc"].to_numpy() == features["bar_end_utc"].to_numpy()[1:]).all()

    latest = features.iloc[-1]
    assert math.isnan(latest["target_log_return"])
    expected_open, expected_close = next_target_bar_bounds("HKEX", last_end)
    assert latest["target_bar_open_utc"] == expected_open
    assert latest["target_bar_close_utc"] == expected_close
    assert expected_open >= last_end


def test_future_price_shock_and_sentiment_blasts_cannot_change_past_features(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    cutoff = insert_bars(conn, "0700.HK", ExchangeCode.HKEX, date(2026, 11, 2), 10)
    insert_bars(conn, "005930.KS", ExchangeCode.KRX, date(2026, 11, 2), 10)
    insert_signal(
        conn,
        signal_id="hk-history",
        symbol="0700.HK",
        exchange=ExchangeCode.HKEX,
        published_at=cutoff - timedelta(hours=5),
        sentiment_score=0.4,
        direction="bullish",
        crowd_price_level=400.0,
    )
    insert_signal(
        conn,
        signal_id="kr-history",
        symbol="005930.KS",
        exchange=ExchangeCode.KRX,
        published_at=cutoff - timedelta(hours=2),
        sentiment_score=-0.3,
        direction="bearish",
    )
    selected = ("0700.HK", "005930.KS")
    before = build_feature_matrix(conn, as_of_utc=cutoff, symbols=selected)
    assert not before.empty

    # A 10x jump plus +-1.0 sentiment at T+1s and T+1h. Price shock is 10x the
    # last close, so any leak into row <= T would be impossible to miss.
    last_close = float(
        before.sort_values("bar_end_utc").iloc[-1]["current_price"]
    )
    insert_bars(
        conn,
        "0700.HK",
        ExchangeCode.HKEX,
        date(2026, 11, 16),
        3,
        base_price=last_close * 10.0,
        index_offset=1_000,
    )
    insert_bars(
        conn,
        "005930.KS",
        ExchangeCode.KRX,
        date(2026, 11, 16),
        3,
        base_price=last_close * 10.0,
        index_offset=1_000,
    )
    for symbol, exchange, source in (
        ("0700.HK", ExchangeCode.HKEX, "lihkg"),
        ("005930.KS", ExchangeCode.KRX, "naver"),
    ):
        for offset, sentiment in ((timedelta(seconds=1), 1.0), (timedelta(hours=1), -1.0)):
            insert_signal(
                conn,
                signal_id=f"{symbol}-blast-{offset}",
                symbol=symbol,
                exchange=exchange,
                published_at=cutoff + offset,
                sentiment_score=sentiment,
                direction="bullish" if sentiment > 0 else "bearish",
                conviction=1.0,
                relevance=1.0,
                source=source,
                crowd_price_level=last_close * 20.0,
            )
    after = build_feature_matrix(
        conn, as_of_utc=cutoff + timedelta(days=6), symbols=selected
    )

    keys = ["symbol", "bar_start_utc"]
    left = (
        before[before["as_of_close_utc"] <= cutoff]
        .loc[:, keys + list(FEATURE_COLUMNS["interaction"])]
        .sort_values(keys)
        .reset_index(drop=True)
    )
    right = (
        after[after["as_of_close_utc"] <= cutoff]
        .loc[:, keys + list(FEATURE_COLUMNS["interaction"])]
        .sort_values(keys)
        .reset_index(drop=True)
    )
    assert len(left) == len(right) == len(before)
    pd.testing.assert_frame_equal(left, right, check_exact=True)

    # Targets are labels, not features: bounds stay deterministic, and only the
    # boundary row's return legitimately becomes known once the next bar exists.
    left_bounds = (
        before.loc[:, keys + ["target_bar_open_utc", "target_bar_close_utc"]]
        .sort_values(keys)
        .reset_index(drop=True)
    )
    right_bounds = (
        after[after["as_of_close_utc"] <= cutoff]
        .loc[:, keys + ["target_bar_open_utc", "target_bar_close_utc"]]
        .sort_values(keys)
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(left_bounds, right_bounds, check_exact=True)


def test_low_relevance_signals_never_reach_stage_3_or_4(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    cutoff = insert_bars(conn, "0700.HK", ExchangeCode.HKEX, date(2026, 11, 2), 8)
    insert_signal(
        conn,
        signal_id="high",
        symbol="0700.HK",
        exchange=ExchangeCode.HKEX,
        published_at=cutoff - timedelta(hours=30),
        sentiment_score=0.5,
        direction="bullish",
    )
    before = build_feature_matrix(conn, as_of_utc=cutoff, symbols=("0700.HK",))

    # relevance 0.49 is below the 0.5 gate: it must not move any feature.
    insert_signal(
        conn,
        signal_id="too-weak",
        symbol="0700.HK",
        exchange=ExchangeCode.HKEX,
        published_at=cutoff - timedelta(hours=2),
        sentiment_score=-1.0,
        direction="bearish",
        conviction=1.0,
        relevance=0.49,
        crowd_price_level=1.0,
    )
    after = build_feature_matrix(conn, as_of_utc=cutoff, symbols=("0700.HK",))
    keys = ["symbol", "bar_start_utc"]
    pd.testing.assert_frame_equal(
        before.loc[:, keys + list(FEATURE_COLUMNS["interaction"])].reset_index(drop=True),
        after.loc[:, keys + list(FEATURE_COLUMNS["interaction"])].reset_index(drop=True),
        check_exact=True,
    )


def test_sentiment_windows_are_weighted_and_causal(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    cutoff = insert_bars(conn, "0700.HK", ExchangeCode.HKEX, date(2026, 11, 2), 6)
    current_bar_start = cutoff - timedelta(minutes=40)
    insert_signal(
        conn,
        signal_id="bull",
        symbol="0700.HK",
        exchange=ExchangeCode.HKEX,
        published_at=current_bar_start + timedelta(minutes=10),
        sentiment_score=1.0,
        direction="bullish",
        conviction=0.5,
        relevance=0.8,
        is_sarcastic=False,
        crowd_price_level=123.0,
    )
    insert_signal(
        conn,
        signal_id="bear",
        symbol="0700.HK",
        exchange=ExchangeCode.HKEX,
        published_at=current_bar_start + timedelta(minutes=20),
        sentiment_score=-0.5,
        direction="bearish",
        conviction=0.2,
        relevance=1.0,
        is_sarcastic=True,
    )
    insert_signal(
        conn,
        signal_id="future",
        symbol="0700.HK",
        exchange=ExchangeCode.HKEX,
        published_at=cutoff + timedelta(seconds=1),
        sentiment_score=-1.0,
        direction="bearish",
        conviction=1.0,
        relevance=1.0,
    )
    features = build_feature_matrix(conn, as_of_utc=cutoff, symbols=("0700.HK",))
    row = features[features["as_of_close_utc"] == cutoff].iloc[0]

    weight_bull = 0.5 * 0.8
    weight_bear = 0.2 * 1.0
    expected = (weight_bull * 1.0 + weight_bear * -0.5) / (weight_bull + weight_bear)
    assert row["bar_sent_count"] == 2
    assert row["bar_sent_mean"] == pytest.approx(expected, rel=1e-12)
    assert row["bar_bull_share"] == pytest.approx(weight_bull / (weight_bull + weight_bear))
    assert row["bar_bear_share"] == pytest.approx(weight_bear / (weight_bull + weight_bear))
    assert row["bar_sarcasm_share"] == pytest.approx(weight_bear / (weight_bull + weight_bear))
    assert row["sent_4h"] == pytest.approx(expected, rel=1e-12)
    assert row["crowd_target_gap_pct"] == pytest.approx(
        (123.0 / row["current_price"] - 1.0) * 100.0
    )
    assert row["has_crowd_target"] == 1.0
    assert row["msg_count_24h"] == 2
    # The future signal must not appear anywhere in this row's windows.
    assert row["bar_sent_count"] == 2


def test_feature_matrix_is_invariant_under_the_host_timezone(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    cutoff = insert_bars(conn, "0700.HK", ExchangeCode.HKEX, date(2026, 11, 2), 6)
    insert_bars(conn, "005930.KS", ExchangeCode.KRX, date(2026, 11, 2), 6)
    selected = ("0700.HK", "005930.KS")
    baseline = build_feature_matrix(conn, as_of_utc=cutoff, symbols=selected)

    original = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "Asia/Seoul"
        time_module.tzset()
        shifted = build_feature_matrix(conn, as_of_utc=cutoff, symbols=selected)
    finally:
        if original is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = original
        time_module.tzset()

    pd.testing.assert_frame_equal(baseline, shifted, check_exact=True)
    assert baseline["bar_end_utc"].dt.tz is not None
    assert str(baseline["bar_end_utc"].dt.tz) == "UTC"


def test_rejects_unknown_ticker_and_missing_bars(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    with pytest.raises(ValueError, match="Unknown ticker"):
        build_feature_matrix(conn, as_of_utc="2026-12-03T00:00:00Z", symbols=("TSLA",))
    with pytest.raises(ValueError, match="No closed 60m bars"):
        build_feature_matrix(conn, as_of_utc="2026-12-03T00:00:00Z", symbols=("0700.HK",))
