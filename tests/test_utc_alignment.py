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
    scraped_at: datetime | str | None = None,
    source: str = "lihkg",
    likes: int | None = None,
    dislikes: int | None = None,
    replies: int | None = None,
    views: int | None = None,
    author_followers: int | None = None,
    is_holder_verified: bool | None = None,
    raw_payload: dict[str, object] | None = None,
) -> dict[str, object]:
    """One ``raw_posts`` row.

    ``published_at`` and ``scraped_at`` are separate arguments on purpose: the
    engagement snapshot is taken at scrape time, and every lookahead case below
    depends on the two being able to differ.
    """
    return {
        "source": source,
        "post_id": post_id,
        "exchange": exchange,
        "symbol": symbol,
        "published_at": published_at,
        "scraped_at": scraped_at if scraped_at is not None else published_at,
        "likes": likes,
        "dislikes": dislikes,
        "replies": replies,
        "views": views,
        "author_followers": author_followers,
        "is_holder_verified": is_holder_verified,
        "raw_payload": raw_payload,
    }


def _news(
    *,
    symbol: str = "0700.HK",
    article_id: str,
    published_at: datetime | str,
    ingested_at: datetime | str | None = None,
    exa_score: float | None = None,
    raw_payload: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "article_id": article_id,
        "symbol": symbol,
        "exchange": "HKEX",
        "url": f"https://example.com/{article_id}",
        "published_at": published_at,
        "ingested_at": ingested_at if ingested_at is not None else published_at,
        "exa_score": exa_score,
        "raw_payload": raw_payload,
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


@pytest.mark.parametrize("lookback", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_lookback_is_rejected(lookback: float) -> None:
    # NaN slips past ``<= 0`` because every NaN comparison is false, and would
    # then fail inside timedelta with a message that never mentions the caller's
    # argument. Reject it up front, with the same error type as any other bad
    # lookback value.
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="finite"):
        eligible_window(close, lookback_hours=lookback)


def test_unknown_symbol_is_rejected(conn) -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="Unknown ticker"):
        fetch_eligible_posts(conn, "9999.HK", close, lookback_hours=6)


def test_eligible_window_is_half_open() -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    start, end = eligible_window(close, lookback_hours=1.5)
    assert start == close - timedelta(minutes=90)
    assert end == close


# --------------------------------------------------------------------------- #
# Snapshot-time gate: engagement is observed at scraped_at, not published_at
# --------------------------------------------------------------------------- #
def test_engagement_observed_at_or_before_the_close_is_preserved(conn) -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    upsert_rows(
        conn,
        "raw_posts",
        [
            _post(
                post_id="observed-at-close",
                published_at=close - timedelta(hours=2),
                scraped_at=close,
                likes=10,
                dislikes=2,
                replies=3,
                views=500,
                author_followers=1_200,
                is_holder_verified=True,
            )
        ],
    )

    (row,) = fetch_eligible_posts(conn, "0700.HK", close, lookback_hours=6)
    assert row["engagement_is_causal"] is True
    assert row["likes"] == 10
    assert row["dislikes"] == 2
    assert row["replies"] == 3
    assert row["views"] == 500
    assert row["author_followers"] == 1_200
    assert row["is_holder_verified"] is True


def test_engagement_scraped_after_the_close_is_masked_not_leaked(conn) -> None:
    # The thread was public (published) two hours before the close, but it was
    # scraped on Thursday. Reading Thursday's like count while predicting the
    # bar after the close would inject the future viral reaction into a
    # historical bar, so every snapshot column must come back NULL.
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    scraped_later = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
    upsert_rows(
        conn,
        "raw_posts",
        [
            _post(
                post_id="scraped-later",
                published_at=close - timedelta(hours=2),
                scraped_at=scraped_later,
                likes=9_999,
                dislikes=1_234,
                replies=777,
                views=1_000_000,
                author_followers=50_000,
                is_holder_verified=True,
            )
        ],
    )

    (row,) = fetch_eligible_posts(conn, "0700.HK", close, lookback_hours=6)
    # The text really was public at the close, so the row stays eligible ...
    assert row["post_id"] == "scraped-later"
    assert row["engagement_is_causal"] is False
    # ... but none of the future snapshot survives.
    assert row["likes"] is None
    assert row["dislikes"] is None
    assert row["reposts"] is None
    assert row["replies"] is None
    assert row["views"] is None
    assert row["author_followers"] is None
    assert row["is_holder_verified"] is None


def test_masking_is_per_row_so_one_query_can_mix_both_cases(conn) -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    upsert_rows(
        conn,
        "raw_posts",
        [
            _post(
                post_id="causal",
                published_at=close - timedelta(hours=3),
                scraped_at=close - timedelta(hours=1),
                likes=4,
            ),
            _post(
                post_id="future",
                published_at=close - timedelta(hours=2),
                scraped_at=close + timedelta(days=1),
                likes=4_000,
            ),
        ],
    )

    rows = fetch_eligible_posts(conn, "0700.HK", close, lookback_hours=6)
    by_post = {row["post_id"]: row for row in rows}
    assert by_post["causal"]["likes"] == 4
    assert by_post["causal"]["engagement_is_causal"] is True
    assert by_post["future"]["likes"] is None
    assert by_post["future"]["engagement_is_causal"] is False


def test_raw_payload_is_excluded_from_posts_by_default(conn) -> None:
    # raw_payload carries LIHKG actor ``ai_*`` labels; it is not needed by the
    # feature builder and its timing is not reviewed for causality.
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    upsert_rows(
        conn,
        "raw_posts",
        [
            _post(
                post_id="with-payload",
                published_at=close - timedelta(hours=1),
                raw_payload={"ai_sentiment": 1.5, "thread_id": "1"},
            )
        ],
    )

    (default_row,) = fetch_eligible_posts(conn, "0700.HK", close, lookback_hours=6)
    assert "raw_payload" not in default_row

    (opt_in,) = fetch_eligible_posts(
        conn, "0700.HK", close, lookback_hours=6, include_raw_payload=True
    )
    assert opt_in["raw_payload"] is not None
    assert "ai_sentiment" in opt_in["raw_payload"]


def test_raw_payload_is_excluded_from_news_by_default(conn) -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    upsert_rows(
        conn,
        "news_articles",
        [
            _news(
                article_id="with-payload",
                published_at=close - timedelta(hours=1),
                raw_payload={"score": 0.9},
            )
        ],
    )

    (default_row,) = fetch_eligible_news(conn, "0700.HK", close, lookback_hours=24)
    assert "raw_payload" not in default_row

    (opt_in,) = fetch_eligible_news(
        conn, "0700.HK", close, lookback_hours=24, include_raw_payload=True
    )
    assert opt_in["raw_payload"] is not None


def test_exa_score_ingested_after_the_close_is_masked(conn) -> None:
    close = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)
    upsert_rows(
        conn,
        "news_articles",
        [
            _news(
                article_id="causal-score",
                published_at=close - timedelta(hours=2),
                ingested_at=close,
                exa_score=0.88,
            ),
            _news(
                article_id="future-score",
                published_at=close - timedelta(hours=1),
                ingested_at=close + timedelta(hours=4),
                exa_score=0.95,
            ),
        ],
    )
    rows = fetch_eligible_news(conn, "0700.HK", close, lookback_hours=24)
    by_id = {row["article_id"]: row for row in rows}
    assert by_id["causal-score"]["exa_score"] == pytest.approx(0.88)
    assert by_id["future-score"]["exa_score"] is None
