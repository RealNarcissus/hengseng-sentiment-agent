"""Exa normalization: strict timestamps, multi-ticker rows, explicit skips."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from hengseng_agent.ingestion.exa_news import (
    build_query,
    ingest_news,
    normalize_results,
    search_symbol,
)
from hengseng_agent.storage.db import init_db
from hengseng_agent.universe import ASSETS_BY_SYMBOL

UTC = timezone.utc
AS_OF = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
SAMSUNG = ASSETS_BY_SYMBOL["005930.KS"]


def result(**overrides: Any) -> SimpleNamespace:
    base = {
        "id": "exa-1",
        "url": "https://www.reuters.com/technology/chip-demand-2026-12-01/",
        "title": "Samsung Electronics lifts chip outlook",
        "published_date": "2026-12-01T09:30:00.000Z",
        "author": "Reuters Staff",
        "score": 0.91,
        "text": "Samsung Electronics said memory demand is recovering.",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_build_query_names_both_scripts_and_the_exchange() -> None:
    assert "Samsung Electronics" in build_query(SAMSUNG)
    assert "005930.KS" in build_query(SAMSUNG)
    assert "삼성전자" in build_query(SAMSUNG)
    assert "0700.HK" in build_query(ASSETS_BY_SYMBOL["0700.HK"])


def test_normalize_result_derives_id_domain_and_utc_instant() -> None:
    batch = normalize_results(
        [result()],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )

    assert batch.results_seen == 1
    assert len(batch.rows) == 1
    row = batch.rows[0]
    expected_id = hashlib.sha1(
        b"https://www.reuters.com/technology/chip-demand-2026-12-01/"
    ).hexdigest()[:24]
    assert row["article_id"] == expected_id
    assert row["symbol"] == "005930.KS"
    assert row["exchange"] == "KRX"
    assert row["source_name"] == "www.reuters.com"
    assert row["published_at"] == datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
    assert row["exa_score"] == pytest.approx(0.91)
    assert row["search_query"] == "q"
    assert row["text"].startswith("Samsung Electronics said")


def test_missing_published_date_is_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    batch = normalize_results(
        [result(published_date=None)],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )

    assert batch.rows == ()
    assert batch.skipped_missing_timestamp == 1
    assert "published_date is missing" in caplog.text


def test_date_only_published_date_is_skipped_not_guessed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    batch = normalize_results(
        [result(published_date="2026-12-01")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )

    assert batch.rows == ()
    assert batch.skipped_date_only == 1
    assert "date-only" in caplog.text


def test_exact_midnight_utc_is_treated_as_a_date_only_placeholder(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Exa normalizes pages without a clock time to 00:00:00Z. Keeping that would
    # let an article published later that day leak into an earlier bar close.
    batch = normalize_results(
        [result(published_date="2026-12-01T00:00:00.000Z")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert batch.rows == ()
    assert batch.skipped_date_only == 1
    assert "exact midnight UTC" in caplog.text

    # A real local midnight with an offset is a genuine instant and is kept.
    kept = normalize_results(
        [result(published_date="2026-12-02T00:00:00+09:00")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert len(kept.rows) == 1
    assert kept.rows[0]["published_at"] == datetime(2026, 12, 1, 15, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "published_date",
    [
        # Regression for the string-regex guard, which only caught the exact
        # ``T00:00:00[.0+]Z`` shape. Every spelling below is the same fabricated
        # instant and must be rejected the same way.
        "2026-12-01T00:00:00.000Z",
        "2026-12-01T00:00:00Z",
        "2026-12-01 00:00:00Z",
        "2026-12-01T00:00Z",
        "2026-12-01T00:00:00+00:00",
        "2026-12-01T00:00:00-00:00",
        "2026-12-01T00:00:00+0000",
        "2026-12-01T00:00:00.000000+00:00",
    ],
)
def test_every_utc_midnight_spelling_is_a_date_only_placeholder(
    published_date: str, caplog: pytest.LogCaptureFixture
) -> None:
    batch = normalize_results(
        [result(published_date=published_date)],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert batch.rows == ()
    assert batch.skipped_date_only == 1
    assert batch.skipped_invalid == 0
    assert "exact midnight UTC" in caplog.text


@pytest.mark.parametrize(
    ("published_date", "expected_utc"),
    [
        # Local midnight with a real offset is a genuine instant: the check must
        # look at the *original* offset, not at the UTC clock time, so both of
        # these stay eligible even though one lands on a UTC clock boundary.
        ("2026-12-02T00:00:00+09:00", datetime(2026, 12, 1, 15, 0, tzinfo=UTC)),
        ("2026-12-01T00:00:00-05:00", datetime(2026, 12, 1, 5, 0, tzinfo=UTC)),
        ("2026-12-01T08:00:00+08:00", datetime(2026, 12, 1, 0, 0, tzinfo=UTC)),
    ],
)
def test_real_offsets_are_kept_even_at_an_exact_utc_clock_boundary(
    published_date: str, expected_utc: datetime
) -> None:
    batch = normalize_results(
        [result(published_date=published_date)],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert len(batch.rows) == 1
    assert batch.rows[0]["published_at"] == expected_utc
    assert batch.skipped_date_only == 0


def test_midnight_utc_after_a_real_offset_is_not_treated_as_a_placeholder() -> None:
    # ``2026-12-01T09:00:00+09:00`` is 00:00Z, i.e. midnight *UTC* but a real
    # clock time in Seoul. Only the fabricated placeholder -- offset zero *and*
    # zero clock time -- is rejected.
    batch = normalize_results(
        [result(published_date="2026-12-02T09:00:00+09:00")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert len(batch.rows) == 1
    assert batch.rows[0]["published_at"] == datetime(2026, 12, 2, 0, 0, tzinfo=UTC)


def test_timestamp_without_offset_is_skipped() -> None:
    batch = normalize_results(
        [result(published_date="2026-12-01T09:30:00")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert batch.rows == ()
    assert batch.skipped_invalid == 1


def test_result_without_url_is_skipped() -> None:
    batch = normalize_results(
        [result(url=None)],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert batch.rows == ()
    assert batch.skipped_invalid == 1


def test_cross_mentioned_ticker_gets_its_own_row() -> None:
    batch = normalize_results(
        [
            result(
                title="삼성전자 + SK하이닉스, HBM 공급 계약",
                text="삼성전자와 SK하이닉스가 함께 수주했다.",
            )
        ],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert [row["symbol"] for row in batch.rows] == ["005930.KS", "000660.KS"]
    assert batch.rows[0]["article_id"] == batch.rows[1]["article_id"]


def test_result_naming_no_universe_ticker_is_skipped_not_credited_to_the_query(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The old behaviour credited the searched ticker automatically, so a query
    # for Samsung Electronics pulled this Samsung SDI story into 005930.KS.
    batch = normalize_results(
        [result(title="Samsung SDI raises battery output", text=None)],
        query="Samsung Electronics 005930.KS 삼성전자 stock news",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert batch.rows == ()
    assert batch.skipped_no_ticker == 1
    assert batch.skipped_invalid == 0
    assert "names a universe ticker" in caplog.text


def test_result_naming_a_ticker_only_in_the_body_is_kept() -> None:
    batch = normalize_results(
        [result(title="Battery supplier wins order", text="삼성전자 向 battery plant 下單")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert [row["symbol"] for row in batch.rows] == ["005930.KS"]


_Tracking_url = (
    "https://www.reuters.com/technology/chip-demand-2026-12-01/"
    "?utm_source=newsletter&utm_medium=email&fbclid=abc123&mc_cid=def&gclid=x"
)


def test_tracking_parameters_are_stripped_before_hashing_but_kept_in_the_url() -> None:
    batch = normalize_results(
        [result(url=_Tracking_url)],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )

    assert len(batch.rows) == 1
    row = batch.rows[0]
    # The URL column stays verbatim: it is the evidence a human follows.
    assert row["url"] == _Tracking_url
    assert row["source_name"] == "www.reuters.com"
    clean = "https://www.reuters.com/technology/chip-demand-2026-12-01/"
    assert row["article_id"] == hashlib.sha1(clean.encode("utf-8")).hexdigest()[:24]


def test_the_same_article_via_a_campaign_link_collapses_to_one_id() -> None:
    clean = "https://www.reuters.com/technology/chip-demand-2026-12-01/"
    batch = normalize_results(
        [
            result(url=clean),
            result(url=f"{clean}?utm_campaign=spring&mc_eid=zzz"),
        ],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert len(batch.rows) == 1


def test_query_parameters_that_identify_the_article_are_preserved() -> None:
    url = "https://news.example.com/story?id=42&utm_source=feed"
    batch = normalize_results(
        [result(url=url)],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    row = batch.rows[0]
    assert row["url"] == url
    canonical = "https://news.example.com/story?id=42"
    assert row["article_id"] == hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:24]


def test_article_outside_the_window_is_dropped() -> None:
    batch = normalize_results(
        [result(published_date="2026-11-01T09:30:00.000Z")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert batch.rows == ()
    assert batch.skipped_out_of_window == 1


def test_article_after_the_cutoff_is_dropped() -> None:
    batch = normalize_results(
        [result(published_date="2026-12-02T12:00:00.000Z")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    # Exactly at the cutoff is still allowed; one microsecond later is not.
    assert len(batch.rows) == 1

    later = normalize_results(
        [result(published_date="2026-12-02T12:00:00.000001Z")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert later.rows == ()
    assert later.skipped_out_of_window == 1


def test_duplicate_urls_collapse_per_symbol() -> None:
    batch = normalize_results(
        [result(), result(), result(url="https://example.com/other")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert len(batch.rows) == 2


# --------------------------------------------------------------------------- #
# Search call and end-to-end ingest
# --------------------------------------------------------------------------- #
@dataclass
class _FakeSearchResponse:
    results: list[SimpleNamespace]


class _FakeExa:
    def __init__(self, results: list[SimpleNamespace]) -> None:
        self._results = results
        self.calls: list[dict[str, Any]] = []

    def search(self, query: str, **kwargs: Any) -> _FakeSearchResponse:
        self.calls.append({"query": query, **kwargs})
        return _FakeSearchResponse(results=list(self._results))


def test_search_symbol_passes_the_utc_window_and_text_limit() -> None:
    exa = _FakeExa([result()])
    query, results = search_symbol(exa, SAMSUNG, as_of_utc=AS_OF, lookback_days=10)

    assert results and query
    call = exa.calls[0]
    assert call["query"] == query
    assert call["num_results"] == 15
    assert call["start_published_date"] == "2026-11-22T12:00:00.000Z"
    assert call["end_published_date"] == "2026-12-02T12:00:00.000Z"
    assert call["contents"] == {"text": {"max_characters": 2500}}


def test_ingest_news_upserts_rows_and_reports_skips(
    caplog: pytest.LogCaptureFixture,
) -> None:
    conn = init_db(":memory:")
    try:
        exa = _FakeExa(
            [
                result(),
                result(published_date=None),
                # A near-miss the search engine returned for the same query.
                result(
                    url="https://example.com/sdi",
                    title="Samsung SDI earnings",
                    text="Samsung SDI said battery demand is recovering.",
                ),
            ]
        )
        with caplog.at_level(logging.WARNING):
            report = ingest_news(
                conn,
                as_of_utc=AS_OF,
                lookback_days=10,
                symbols=["005930.KS"],
                exa=exa,
            )

        assert report.items_seen == 3
        assert report.rows_written == 1
        assert report.skipped_missing_timestamp == 1
        assert report.skipped_no_ticker == 1
        assert report.by_symbol == {"005930.KS": 1}

        stored = conn.execute(
            "SELECT symbol, source_name, published_at FROM news_articles"
        ).fetchall()
        assert stored == [
            ("005930.KS", "www.reuters.com", datetime(2026, 12, 1, 9, 30, tzinfo=UTC))
        ]

        # Re-ingesting the same article must update, not duplicate.
        ingest_news(
            conn,
            as_of_utc=AS_OF,
            lookback_days=10,
            symbols=["005930.KS"],
            exa=_FakeExa([result()]),
        )
        assert conn.execute("SELECT count(*) FROM news_articles").fetchone()[0] == 1
    finally:
        conn.close()


def test_ingest_news_rejects_unknown_ticker() -> None:
    conn = init_db(":memory:")
    try:
        with pytest.raises(ValueError, match="Unknown ticker"):
            ingest_news(conn, symbols=["9999.HK"], exa=_FakeExa([]))
    finally:
        conn.close()


def test_published_at_is_always_timezone_aware() -> None:
    batch = normalize_results(
        [result(published_date="2026-12-01T18:30:00+09:00")],
        query="q",
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert batch.rows[0]["published_at"] == datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
    assert batch.rows[0]["published_at"].utcoffset() == timedelta(0)
