"""Causal support/resistance engine: methods, boundaries, and persistence."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
import pytest

from hengseng_agent.analytics import support_resistance as sr_module
from hengseng_agent.analytics.support_resistance import (
    SRLevel,
    SupportResistanceSummary,
    _atr,
    compute_support_resistance,
    confirmed_pivot_points,
    fractal_levels,
    level_id_for,
    load_bars,
    persist_support_resistance,
    round_number_levels,
    round_step_for_price,
    volume_profile_levels,
)
from hengseng_agent.ingestion.market import bar_span_local
from hengseng_agent.storage.db import init_db
from hengseng_agent.storage.writers import upsert_rows
from hengseng_agent.universe import ExchangeCode

UTC = timezone.utc
HKT = ZoneInfo("Asia/Hong_Kong")

HKEX_BUCKETS: tuple[tuple[int, int], ...] = (
    (9, 30),
    (10, 30),
    (11, 30),
    (12, 30),
    (13, 30),
    (14, 30),
    (15, 30),
)


def trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def hourly_series(
    start: date = date(2026, 9, 1),
    days: int = 40,
    *,
    base: float = 100.0,
    amplitude: float = 5.0,
    period: float = 6.0,
    volume_at: float | None = 102.0,
) -> list[dict[str, object]]:
    bars: list[dict[str, object]] = []
    index = 0
    for trading_date in trading_days(start, days):
        for hour, minute in HKEX_BUCKETS:
            span = bar_span_local(
                ExchangeCode.HKEX,
                60,
                datetime.combine(trading_date, time(hour, minute), tzinfo=HKT),
            )
            start_utc, end_utc = span.to_utc()
            close = base + amplitude * math.sin(index / period)
            if volume_at is None:
                volume = 1_000.0
            else:
                volume = 1_000.0 + 9_000.0 * math.exp(-(((close - volume_at) / 0.4) ** 2))
            bars.append(
                {
                    "bar_start_utc": start_utc,
                    "bar_end_utc": end_utc,
                    "open": close,
                    "high": close + 0.5,
                    "low": close - 0.5,
                    "close": close,
                    "volume": volume,
                }
            )
            index += 1
    return bars


def daily_series(
    start: date = date(2026, 9, 1),
    days: int = 40,
    *,
    base: float = 100.0,
    amplitude: float = 3.0,
    period: float = 4.0,
) -> list[dict[str, object]]:
    bars: list[dict[str, object]] = []
    for index, trading_date in enumerate(trading_days(start, days)):
        span = bar_span_local(ExchangeCode.HKEX, 1440, datetime.combine(trading_date, time(0, 0)))
        start_utc, end_utc = span.to_utc()
        close = base + amplitude * math.sin(index / period)
        bars.append(
            {
                "bar_start_utc": start_utc,
                "bar_end_utc": end_utc,
                "open": close,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 100_000.0,
            }
        )
    return bars


def insert_bars(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    exchange: str,
    interval_minutes: int,
    bars: list[dict[str, object]],
) -> int:
    ingested_at = datetime.now(UTC)
    rows = [
        {
            "symbol": symbol,
            "exchange": exchange,
            "interval_minutes": interval_minutes,
            "source": "test",
            "ingested_at": ingested_at,
            **bar,
            "volume": int(round(float(bar["volume"]))),  # type: ignore[arg-type]
        }
        for bar in bars
    ]
    return upsert_rows(conn, "ohlcv_bars", rows)


@pytest.fixture
def conn(tmp_path: Path):
    connection = init_db(tmp_path / "hengseng.duckdb")
    yield connection
    connection.close()


@pytest.fixture
def market(conn: duckdb.DuckDBPyConnection) -> tuple[str, datetime]:
    hourly = hourly_series()
    daily = daily_series()
    assert insert_bars(conn, "0700.HK", "HKEX", 60, hourly) == len(hourly)
    assert insert_bars(conn, "0700.HK", "HKEX", 1440, daily) == len(daily)
    last_end = max(bar["bar_end_utc"] for bar in hourly)
    assert isinstance(last_end, datetime)
    return "0700.HK", last_end


def test_load_bars_includes_a_bar_closing_exactly_at_as_of(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    bars = hourly_series(days=1)
    insert_bars(conn, "0700.HK", "HKEX", 60, bars)
    boundary = bars[2]["bar_end_utc"]
    assert isinstance(boundary, datetime)
    loaded = load_bars(conn, "0700.HK", 60, boundary)
    assert len(loaded) == 3
    assert loaded["bar_end_utc"].iloc[-1] == boundary


def test_current_price_comes_from_latest_closed_reference_bar(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    bars = hourly_series(days=1)
    bars[0]["close"] = 100.0
    bars[0]["open"] = 100.0
    bars[0]["high"] = 100.5
    bars[0]["low"] = 99.5
    bars[1]["close"] = 4242.0
    bars[1]["open"] = 4242.0
    bars[1]["high"] = 4242.5
    bars[1]["low"] = 4241.5
    insert_bars(conn, "0700.HK", "HKEX", 60, bars[:2])
    as_of = bars[0]["bar_end_utc"]
    assert isinstance(as_of, datetime)
    summary = compute_support_resistance(conn, "0700.HK", as_of)
    assert summary.current_price == 100.0


def test_future_bars_do_not_change_causal_levels(
    conn: duckdb.DuckDBPyConnection, market: tuple[str, datetime]
) -> None:
    symbol, as_of = market
    before = compute_support_resistance(conn, symbol, as_of)
    assert before.levels, "the fixture must produce at least one level"

    future_start = trading_days(date(2026, 11, 1), 12)
    future_hourly: list[dict[str, object]] = []
    future_daily: list[dict[str, object]] = []
    for index, trading_date in enumerate(future_start):
        for hour, minute in HKEX_BUCKETS:
            span = bar_span_local(
                ExchangeCode.HKEX,
                60,
                datetime.combine(trading_date, time(hour, minute), tzinfo=HKT),
            )
            start_utc, end_utc = span.to_utc()
            close = 5_000.0 + 500.0 * math.sin(index)
            future_hourly.append(
                {
                    "bar_start_utc": start_utc,
                    "bar_end_utc": end_utc,
                    "open": close,
                    "high": close + 10.0,
                    "low": close - 10.0,
                    "close": close,
                    "volume": 9_000_000.0,
                }
            )
        span = bar_span_local(ExchangeCode.HKEX, 1440, datetime.combine(trading_date, time(0, 0)))
        start_utc, end_utc = span.to_utc()
        future_daily.append(
            {
                "bar_start_utc": start_utc,
                "bar_end_utc": end_utc,
                "open": 5_000.0,
                "high": 5_100.0,
                "low": 4_900.0,
                "close": 5_000.0,
                "volume": 9_000_000.0,
            }
        )
    insert_bars(conn, symbol, "HKEX", 60, future_hourly)
    insert_bars(conn, symbol, "HKEX", 1440, future_daily)

    after = compute_support_resistance(conn, symbol, as_of)
    assert after == before


def test_fractal_requires_the_right_confirmation_bar_to_have_closed() -> None:
    start = datetime(2026, 12, 1, 1, 30, tzinfo=UTC)
    ends = [start + timedelta(hours=index) for index in range(7)]
    highs = [1.0, 2.0, 3.0, 5.0, 4.0, 3.0, 2.0]
    bars = pd.DataFrame(
        {
            "bar_end_utc": ends,
            "high": highs,
            "low": [value - 0.5 for value in highs],
            "close": highs,
        }
    )
    # The pivot at index 3 needs index 5 to confirm (left=right=2).
    assert confirmed_pivot_points(bars, 2, 2, ends[4], "high") == []
    assert confirmed_pivot_points(bars, 2, 2, ends[5], "high") == [(ends[5], 5.0)]


def test_fractal_levels_cluster_confirmed_pivots() -> None:
    hourly = pd.DataFrame(hourly_series(days=20))
    empty_daily = pd.DataFrame(columns=["bar_end_utc", "high", "low", "close"])
    as_of = hourly["bar_end_utc"].iloc[-1]
    current = float(hourly["close"].iloc[-1])
    levels = fractal_levels(
        hourly,
        empty_daily,
        as_of_utc=as_of,
        current_price=current,
        tolerance=1.0,
    )
    assert levels
    assert all(level.method == "fractal" for level in levels)
    assert all(0.0 < level.strength <= 1.0 for level in levels)
    assert all(level.touches >= 1 for level in levels)
    assert {level.level_type for level in levels} <= {"support", "resistance"}


def test_volume_profile_finds_a_high_volume_node() -> None:
    prices = [98.0 + index * 0.35 for index in range(41)]
    volumes = [10.0 + 10_000.0 * math.exp(-(((price - 100.0) / 0.5) ** 2)) for price in prices]
    bars = pd.DataFrame(
        {
            "low": [price - 0.05 for price in prices],
            "high": [price + 0.05 for price in prices],
            "volume": volumes,
        }
    )
    levels = volume_profile_levels(bars, current_price=105.0, tolerance=0.5)
    assert levels
    assert all(level.method == "volume_profile" for level in levels)
    assert any(99.0 <= level.price <= 101.0 for level in levels)
    assert all(0.0 < level.strength <= 1.0 for level in levels)


def test_round_number_grid_adapts_to_price_scale() -> None:
    as_of = datetime(2026, 12, 2, 8, 10, tzinfo=UTC)
    hkd_bars = pd.DataFrame(
        {
            "bar_end_utc": [as_of - timedelta(days=index) for index in range(40)],
            "low": [340.0] * 40,
            "high": [360.0] * 40,
        }
    )
    krw_bars = pd.DataFrame(
        {
            "bar_end_utc": [as_of - timedelta(days=index) for index in range(40)],
            "low": [190_000.0] * 40,
            "high": [196_000.0] * 40,
        }
    )

    assert round_step_for_price(350.0) == 5.0
    assert round_step_for_price(193_200.0) == 2_000.0

    hkd = round_number_levels(
        hkd_bars, as_of_utc=as_of, current_price=350.0, tolerance=0.5
    )
    krw = round_number_levels(
        krw_bars, as_of_utc=as_of, current_price=193_200.0, tolerance=50.0
    )
    assert hkd and krw
    assert all(level.price % 5.0 == pytest.approx(0.0, abs=1e-9) for level in hkd)
    assert all(level.price % 2_000.0 == pytest.approx(0.0, abs=1e-9) for level in krw)
    assert any(level.price == pytest.approx(345.0) for level in hkd)
    assert any(level.price == pytest.approx(194_000.0) for level in krw)
    assert all(level.method == "round_number" for level in hkd + krw)
    assert all(0.0 < level.strength <= 1.0 for level in hkd + krw)


def test_summary_partitions_and_combines_all_three_methods(
    conn: duckdb.DuckDBPyConnection, market: tuple[str, datetime]
) -> None:
    symbol, as_of = market
    summary = compute_support_resistance(conn, symbol, as_of, max_levels=8)

    assert isinstance(summary, SupportResistanceSummary)
    assert summary.current_price > 0
    assert summary.atr_14 is not None and summary.atr_14 > 0
    assert summary.supports and summary.resistances
    assert all(level.price < summary.current_price for level in summary.supports)
    assert all(level.price > summary.current_price for level in summary.resistances)
    assert all(0.0 <= level.strength <= 1.0 for level in summary.levels)
    assert all(level.touches >= 0 for level in summary.levels)
    assert all(
        abs(level.price - summary.current_price) / summary.current_price <= 0.15 + 1e-12
        for level in summary.levels
    )
    assert {level.method for level in summary.levels} == {
        "fractal",
        "volume_profile",
        "round_number",
    }

    assert summary.nearest_support is not None
    assert summary.nearest_resistance is not None
    # The nearest level may sit outside the persisted top-N, but it can never be
    # farther than the closest persisted level on that side.
    assert summary.nearest_support >= max(level.price for level in summary.supports) - 1e-9
    assert summary.nearest_resistance <= min(level.price for level in summary.resistances) + 1e-9
    assert summary.dist_to_support_pct is not None and summary.dist_to_support_pct > 0
    assert summary.dist_to_resistance_pct is not None and summary.dist_to_resistance_pct > 0
    # Ranked lists are capped per side.
    assert len(summary.supports) <= 8
    assert len(summary.resistances) <= 8


def test_atr_uses_wilder_sma_seed() -> None:
    bars = pd.DataFrame(
        {
            "high": [10.0, 12.0, 12.0, 13.0, 15.0],
            "low": [9.0, 10.0, 10.0, 11.0, 13.0],
            "close": [9.5, 11.0, 11.0, 12.0, 14.0],
        }
    )
    # True ranges: [2.5, 2.0, 2.0, 3.0]. Wilder seeds with
    # mean(2.5, 2.0, 2.0) = 13/6, then smooths the final range:
    # (13/6 * 2 + 3) / 3 = 22/9.
    assert _atr(bars, period=3) == pytest.approx(22.0 / 9.0)


def test_nearest_levels_come_from_untruncated_candidates(
    conn: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    bars = hourly_series(days=2)
    insert_bars(conn, "0700.HK", "HKEX", 60, bars)
    as_of = bars[-1]["bar_end_utc"]
    assert isinstance(as_of, datetime)
    current = float(bars[-1]["close"])

    weak_near_support = SRLevel(
        price=current * 0.99, level_type="support", method="round_number", strength=0.05, touches=1
    )
    strong_far_support = SRLevel(
        price=current * 0.90, level_type="support", method="fractal", strength=0.90, touches=5
    )
    weak_near_resistance = SRLevel(
        price=current * 1.01,
        level_type="resistance",
        method="round_number",
        strength=0.05,
        touches=1,
    )
    strong_far_resistance = SRLevel(
        price=current * 1.10,
        level_type="resistance",
        method="fractal",
        strength=0.90,
        touches=5,
    )
    monkeypatch.setattr(
        sr_module,
        "fractal_levels",
        lambda *args, **kwargs: [strong_far_support, strong_far_resistance],
    )
    monkeypatch.setattr(sr_module, "volume_profile_levels", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        sr_module,
        "round_number_levels",
        lambda *args, **kwargs: [weak_near_support, weak_near_resistance],
    )

    summary = compute_support_resistance(conn, "0700.HK", as_of, max_levels=1)
    # Ranking keeps only the far, stronger levels in the persisted top-1 ...
    assert [level.price for level in summary.supports] == [pytest.approx(current * 0.90)]
    assert [level.price for level in summary.resistances] == [pytest.approx(current * 1.10)]
    # ... but the reported nearest levels are the true closest candidates.
    assert summary.nearest_support == pytest.approx(current * 0.99)
    assert summary.nearest_resistance == pytest.approx(current * 1.01)


def test_levels_persist_with_deterministic_ids(
    conn: duckdb.DuckDBPyConnection, market: tuple[str, datetime]
) -> None:
    symbol, as_of = market
    summary = compute_support_resistance(conn, symbol, as_of)
    written = persist_support_resistance(conn, summary)
    assert written == len(summary.levels)

    stored = conn.execute(
        "SELECT level_id, level_price, level_type, method, strength, touches, created_at "
        "FROM support_resistance_levels ORDER BY level_id"
    ).fetchall()
    assert len(stored) == len(summary.levels)
    for level_id, price, level_type, method, strength, touches, created_at in stored:
        assert level_id.startswith("sr_")
        assert level_id == level_id_for(
            symbol, method, level_type, as_of, price, summary.reference_interval_minutes
        )
        assert 0.0 <= strength <= 1.0
        assert touches >= 0
        assert created_at.tzinfo is not None
        if level_type == "support":
            assert price < summary.current_price
        else:
            assert price > summary.current_price

    # Re-running the same as_of is an idempotent upsert, not a duplicate row.
    persist_support_resistance(conn, summary)
    assert conn.execute("SELECT count(*) FROM support_resistance_levels").fetchone()[0] == len(
        summary.levels
    )


def test_level_id_is_order_and_instance_independent() -> None:
    as_of = datetime(2026, 12, 2, 8, 10, tzinfo=UTC)
    first = level_id_for("0700.HK", "fractal", "support", as_of, 345.0, 60)
    second = level_id_for("0700.HK", "fractal", "support", as_of, 345.0, 60)
    other_method = level_id_for("0700.HK", "round_number", "support", as_of, 345.0, 60)
    other_interval = level_id_for("0700.HK", "fractal", "support", as_of, 345.0, 1440)
    assert first == second
    assert first != other_method
    assert first != other_interval


def test_compute_rejects_unknown_symbol_at_any_time(conn: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(ValueError, match="Unknown ticker"):
        compute_support_resistance(conn, "TSLA", datetime.now(UTC))


def test_compute_requires_closed_reference_bars(conn: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(ValueError, match="no closed 60m bars"):
        compute_support_resistance(conn, "0700.HK", datetime.now(UTC))


def test_compute_rejects_naive_as_of(conn: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(ValueError, match="Naive"):
        compute_support_resistance(conn, "0700.HK", datetime(2026, 12, 2, 8, 10))


def test_sr_level_strength_bounds_are_respected() -> None:
    level = SRLevel(price=1.0, level_type="support", method="fractal", strength=1.0, touches=0)
    assert level.strength == 1.0
