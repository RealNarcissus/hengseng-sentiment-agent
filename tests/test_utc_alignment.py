"""Zero-lookahead alignment between social/news timestamps and bar closes.

Every case below is expressed in UTC instants that correspond to real exchange
clock times, so a regression in either the schema (``TIMESTAMPTZ``), the
``ensure_utc`` gate, or the SQL bounds shows up as a wrong inclusion decision.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from hengseng_agent.calendar import session_windows_utc
from hengseng_agent.ingestion.alignment import (
    eligible_window,
    fetch_eligible_news,
    fetch_eligible_posts,
)
from hengseng_agent.storage.db import init_db
from hengseng_agent.storage.writers import upsert_rows
from hengseng_agent.time_utils import ensure_utc
from hengseng_agent.universe import ExchangeCode

UTC = timezone.utc
HKT = ZoneInfo("Asia/Hong_Kong")
KST = ZoneInfo("Asia/Seoul")
TRADING_DATE = date(2026, 12, 2)


def _post(
    *,
    symbol: str = "0700.HK",
    exchange: str = "HKEX",
    post_id: str,
    published_at: datetime | str,
    source: str = "lihkg",
) -> dict[str, object]:
    return {
        "source": source,
        "post_id": post_id,
        "exchange": exchange,
        "symbol": symbol,
        "published_at": published_at,
        "scraped_at": published_at,
    }


def _news(
    *,
    symbol: str = "0700.HK",
    article_id: str,
    published_at: datetime | str,
) -> dict[str, object]:
    return {
        "article_id": article_id,
        "symbol": symbol,
        "exchange": "HKEX",
        "url": f"https://example.com/{article_id}",
        "published_at": published_at,
        "ingested_at": published_at,
    }


@pytest.fixture()
def conn():
    connection = init_db(":memory:")
    try:
        yield connection
    finally:
        connection.close()


def test_hkex_morning_close_comes_from_the_exchange_calendar() -> None:
    windows = session_windows_utc(ExchangeCode.HKEX, TRADING_DATE)
    assert windows[0].start_utc == datetime(2026, 12, 2, 1, 30, tzinfo=UTC)
    assert windows[0].end_utc == datetime(2026, 12, 2, 4, 0, tzinfo=UTC)  # 12:00 HKT
    assert windows[1].start_utc == datetime(2026, 12, 2, 5, 0, tzinfo=UTC)  # 13:00 HKT


def test_post_exactly_at_the_bar_close_is_included(conn) -> None:
    morning_close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    upsert_rows(conn, "raw_posts", [_post(post_id="at-close", published_at=morning_close)])

    rows = fetch_eligible_posts(conn, "0700.HK", morning_close, lookback_hours=6)
    assert [row["post_id"] for row in rows] == ["at-close"]


def test_post_one_microsecond_after_the_bar_close_is_excluded(conn) -> None:
    morning_close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    upsert_rows(
        conn,
        "raw_posts",
        [
            _post(post_id="at-close", published_at=morning_close),
            _post(
                post_id="after-close",
                published_at=morning_close + timedelta(microseconds=1),
            ),
        ],
    )

    rows = fetch_eligible_posts(conn, "0700.HK", morning_close, lookback_hours=6)
    assert [row["post_id"] for row in rows] == ["at-close"]


def test_lunch_break_post_is_excluded_at_the_morning_close_then_included(conn) -> None:
    # 12:30 HKT is inside the HKEX lunch break.
    lunch_post = datetime(2026, 12, 2, 12, 30, tzinfo=HKT)
    assert lunch_post.astimezone(UTC) == datetime(2026, 12, 2, 4, 30, tzinfo=UTC)
    upsert_rows(conn, "raw_posts", [_post(post_id="lunch", published_at=lunch_post)])

    morning_close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)  # 12:00 HKT
    assert fetch_eligible_posts(conn, "0700.HK", morning_close, lookback_hours=6) == []

    afternoon_bar_close = datetime(2026, 12, 2, 5, 30, tzinfo=UTC)  # 13:30 HKT
    rows = fetch_eligible_posts(
        conn, "0700.HK", afternoon_bar_close, lookback_hours=6
    )
    assert [row["post_id"] for row in rows] == ["lunch"]


def test_naver_kst_timestamp_is_aligned_to_the_true_utc_instant(conn) -> None:
    # Written at 2026-12-02 02:42:02 KST == 2026-12-01 17:42:02 UTC.
    written_at = "2026-12-02T02:42:02+09:00"
    published = ensure_utc(written_at)
    assert published == datetime(2026, 12, 1, 17, 42, 2, tzinfo=UTC)

    upsert_rows(
        conn,
        "raw_posts",
        [_post(symbol="005930.KS", exchange="KRX", post_id="433204667", published_at=written_at, source="naver")],
    )

    # The KRX 09:00-10:00 KST bar on 12-02 closes at 01:00 UTC and must see it.
    assert len(fetch_eligible_posts(conn, "005930.KS", "2026-12-02T01:00:00Z", lookback_hours=24)) == 1
    # One microsecond before the post, it must not.
    assert (
        fetch_eligible_posts(
            conn,
            "005930.KS",
            published - timedelta(microseconds=1),
            lookback_hours=24,
        )
        == []
    )


def test_lookback_lower_bound_is_exclusive(conn) -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    start = close - timedelta(hours=6)
    upsert_rows(
        conn,
        "raw_posts",
        [
            _post(post_id="at-window-start", published_at=start),
            _post(post_id="just-inside", published_at=start + timedelta(microseconds=1)),
        ],
    )

    rows = fetch_eligible_posts(conn, "0700.HK", close, lookback_hours=6)
    assert [row["post_id"] for row in rows] == ["just-inside"]


def test_results_are_ordered_by_publication_time(conn) -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    upsert_rows(
        conn,
        "raw_posts",
        [
            _post(post_id="late", published_at=close - timedelta(minutes=1)),
            _post(post_id="early", published_at=close - timedelta(hours=3)),
            _post(post_id="middle", published_at=close - timedelta(hours=1)),
        ],
    )
    rows = fetch_eligible_posts(conn, "0700.HK", close, lookback_hours=6)
    assert [row["post_id"] for row in rows] == ["early", "middle", "late"]


def test_rows_for_other_symbols_are_not_returned(conn) -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    upsert_rows(
        conn,
        "raw_posts",
        [
            _post(post_id="tencent", published_at=close),
            _post(post_id="smic", symbol="0981.HK", published_at=close),
        ],
    )
    rows = fetch_eligible_posts(conn, "0700.HK", close, lookback_hours=6)
    assert [row["post_id"] for row in rows] == ["tencent"]


def test_news_uses_the_same_strict_gate(conn) -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    upsert_rows(
        conn,
        "news_articles",
        [
            _news(article_id="at-close", published_at=close),
            _news(
                article_id="after-close",
                published_at=close + timedelta(microseconds=1),
            ),
            _news(
                article_id="stale",
                published_at=close - timedelta(days=30),
            ),
        ],
    )

    rows = fetch_eligible_news(conn, "0700.HK", close, lookback_hours=24)
    assert [row["article_id"] for row in rows] == ["at-close"]
    assert rows[0]["published_at"].utcoffset() == timedelta(0)
    assert rows[0]["published_at"].tzinfo is not None


def test_naive_cutoff_is_rejected(conn) -> None:
    with pytest.raises(ValueError, match="Naive"):
        fetch_eligible_posts(
            conn, "0700.HK", datetime(2026, 12, 2, 4, 0), lookback_hours=6
        )
    with pytest.raises(ValueError, match="Naive"):
        fetch_eligible_news(conn, "0700.HK", "2026-12-02T04:00:00", lookback_hours=6)
    with pytest.raises(ValueError, match="Naive"):
        eligible_window(datetime(2026, 12, 2, 4, 0), lookback_hours=6)


def test_invalid_lookback_is_rejected() -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="lookback_hours"):
        eligible_window(close, lookback_hours=0)
    with pytest.raises(ValueError, match="lookback_hours"):
        eligible_window(close, lookback_hours=-1)
    with pytest.raises(TypeError, match="lookback_hours"):
        eligible_window(close, lookback_hours=True)  # type: ignore[arg-type]


def test_unknown_symbol_is_rejected(conn) -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="Unknown ticker"):
        fetch_eligible_posts(conn, "9999.HK", close, lookback_hours=6)


def test_eligible_window_is_half_open() -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    start, end = eligible_window(close, lookback_hours=1.5)
    assert start == close - timedelta(minutes=90)
    assert end == close
