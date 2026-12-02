"""Apify payload normalization against the real actor samples in ``samples/``.

The parsers are pure functions over dataset items, so every expectation below is
checked against a payload actually returned by the live actors (see ``samples/``)
or a copy of one with a single field changed to exercise a branch.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from hengseng_agent.ingestion.apify_social import (
    LIHKG_ACTOR_ID,
    NAVER_ACTOR_ID,
    TELEGRAM_ACTOR_ID,
    TelegramChannel,
    build_lihkg_input,
    build_naver_input,
    build_telegram_inputs,
    ingest_social,
    parse_lihkg,
    parse_naver,
    parse_telegram,
    run_actor,
)
from hengseng_agent.storage.db import init_db
from hengseng_agent.time_utils import ensure_utc
from hengseng_agent.universe import ExchangeCode

UTC = timezone.utc
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"
AS_OF = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)


def load_sample(prefix: str) -> list[dict[str, Any]]:
    matches = sorted(SAMPLES_DIR.glob(f"dataset_{prefix}_*.json"))
    assert len(matches) == 1, f"Expected one sample for {prefix}, found {matches}"
    payload = json.loads(matches[0].read_text(encoding="utf-8"))
    assert isinstance(payload, list) and payload
    return payload


# --------------------------------------------------------------------------- #
# Run inputs
# --------------------------------------------------------------------------- #
def test_lihkg_input_is_a_bounded_search() -> None:
    payload = build_lihkg_input(["騰訊", "美團"], lookback_days=10)
    assert payload["mode"] == "search"
    assert payload["order"] == "desc_reply_time"
    assert payload["dateFrom"] == "10d"
    assert payload["aiLabels"] is False
    assert payload["keywords"] == ["騰訊", "美團"]
    assert 0 < payload["maxItems"] <= 80
    assert payload["proxyConfiguration"] == {"useApifyProxy": True}


def test_naver_input_uses_a_korea_time_cutoff() -> None:
    # 2026-12-01T20:00Z is already 12-02 05:00 KST. A UTC-only subtraction
    # would emit 11-21 and silently lose a day of Korean posts.
    payload = build_naver_input(
        ["005930", "000660"], as_of_utc="2026-12-01T20:00:00Z", lookback_days=10
    )
    assert payload["stocks"] == ["005930", "000660"]
    assert payload["dateFrom"] == "2026-11-22"
    assert payload["maxResults"] == 150

    # The same cutoff taken from the naive UTC date loses a day of KST posts.
    utc_cutoff = (ensure_utc("2026-12-01T20:00:00Z") - timedelta(days=10)).date()
    assert utc_cutoff.isoformat() == "2026-11-21"
    assert payload["dateFrom"] == "2026-11-22"


def test_telegram_inputs_are_grouped_by_message_budget() -> None:
    channels = (
        TelegramChannel("StockIntelligenceNews", ExchangeCode.HKEX, 300),
        TelegramChannel("rthk_new_c", ExchangeCode.HKEX, 300),
        TelegramChannel("meritz_research", ExchangeCode.KRX, 150),
    )
    inputs = build_telegram_inputs(channels, lookback_days=10)
    assert [item["maxMessages"] for item in inputs] == [150, 300]
    for item in inputs:
        assert item["lastNDays"] == 10
        assert item["includeChannelInfo"] is True
        assert item["includeComments"] is False
        assert "keywords" not in item
    assert inputs[0]["channels"] == ["meritz_research"]
    assert inputs[1]["channels"] == ["StockIntelligenceNews", "rthk_new_c"]


def test_lookback_must_be_positive() -> None:
    with pytest.raises(ValueError, match="lookback_days"):
        build_lihkg_input(["騰訊"], lookback_days=0)
    with pytest.raises(ValueError, match="lookback_days"):
        parse_lihkg([], as_of_utc=AS_OF, lookback_days=-1)


# --------------------------------------------------------------------------- #
# LIHKG
# --------------------------------------------------------------------------- #
def test_lihkg_sample_rows_are_utc_tencent_threads() -> None:
    batch = parse_lihkg(
        load_sample("lihkg-scraper-en"), as_of_utc=AS_OF, lookback_days=45
    )

    assert batch.items_seen == 5
    assert batch.skipped_invalid == 0
    assert batch.skipped_out_of_window == 0
    assert len(batch.rows) == 5
    assert {row["symbol"] for row in batch.rows} == {"0700.HK"}

    first = batch.rows[0]
    assert first["source"] == "lihkg"
    assert first["post_id"] == "4182636"
    assert first["exchange"] == "HKEX"
    assert first["published_at"] == datetime(2026, 11, 20, 5, 29, 54, tzinfo=UTC)
    assert first["scraped_at"] == datetime(2026, 12, 1, 17, 44, 30, 417000, tzinfo=UTC)
    assert first["title"].startswith("特朗普政府半年核准")
    assert first["text"] is None  # search mode returns no body for this thread
    assert first["author"] == "超級無敵我愛你"
    assert first["url"] == "https://lihkg.com/thread/4182636/page/1"
    assert first["likes"] == 3
    assert first["dislikes"] == 4
    assert first["replies"] == 14
    assert first["language"] == "zh-HK"
    assert first["raw_payload"]["thread_id"] == "4182636"


def test_lihkg_rows_outside_the_window_are_dropped() -> None:
    batch = parse_lihkg(
        load_sample("lihkg-scraper-en"), as_of_utc=AS_OF, lookback_days=10
    )
    assert batch.rows == ()
    assert batch.skipped_out_of_window == 5


def test_lihkg_source_query_anchors_an_unmatched_title() -> None:
    item = {
        "thread_id": "9999999",
        "title": "今日港股討論區",
        "content": None,
        "own_text": "大家點睇?",
        "created_at": "2026-12-01T03:00:00.000Z",
        "scraped_at": "2026-12-01T03:05:00.000Z",
        "author": "測試",
        "thread_url": "https://lihkg.com/thread/9999999/page/1",
        "like_count": 1,
        "dislike_count": 0,
        "reply_count": 2,
        "source_query": "騰訊",
    }
    batch = parse_lihkg([item], as_of_utc=AS_OF, lookback_days=10)
    assert [row["symbol"] for row in batch.rows] == ["0700.HK"]
    assert batch.skipped_no_ticker == 0


def test_lihkg_unmatched_without_anchor_is_counted() -> None:
    item = {
        "thread_id": "8888888",
        "title": "天文台颱風消息",
        "created_at": "2026-12-01T03:00:00.000Z",
        "source_query": "美團",
    }
    batch = parse_lihkg([item], as_of_utc=AS_OF, lookback_days=10)
    # The anchor still attributes it to Meituan: the search was scoped to it.
    assert [row["symbol"] for row in batch.rows] == ["3690.HK"]

    no_anchor = dict(item, thread_id="8888889", source_query=None)
    batch = parse_lihkg([no_anchor], as_of_utc=AS_OF, lookback_days=10)
    assert batch.rows == ()
    assert batch.skipped_no_ticker == 1


def test_lihkg_duplicate_items_are_collapsed() -> None:
    items = load_sample("lihkg-scraper-en")[:1]
    batch = parse_lihkg(items * 3, as_of_utc=AS_OF, lookback_days=45)
    assert batch.items_seen == 3
    assert len(batch.rows) == 1


# --------------------------------------------------------------------------- #
# Naver
# --------------------------------------------------------------------------- #
def test_naver_sample_converts_kst_to_utc_and_keeps_holder_flag() -> None:
    batch = parse_naver(
        load_sample("naver-stock-discussion-scraper"),
        as_of_utc=AS_OF,
        lookback_days=2,
    )

    assert batch.items_seen == 10
    assert batch.skipped_invalid == 0
    assert len(batch.rows) == 11  # one post cross-mentions SK Hynix

    first = batch.rows[0]
    assert first["source"] == "naver"
    assert first["post_id"] == "005930:433204667"
    assert first["symbol"] == "005930.KS"
    assert first["exchange"] == "KRX"
    assert first["published_at"] == datetime(2026, 12, 1, 17, 42, 2, tzinfo=UTC)
    assert first["scraped_at"] == datetime(2026, 12, 1, 17, 51, 31, 452000, tzinfo=UTC)
    assert first["is_holder_verified"] is False
    assert first["views"] == 21
    assert first["likes"] == 3
    assert first["dislikes"] == 2
    assert first["author"] == "깃털"
    assert first["author_id"] == "29360965215496177"
    assert first["language"] == "ko"
    assert first["title"] == "오늘 플러스 5%이상입니다."


def test_naver_board_plus_cross_mentioned_peer_yields_two_rows() -> None:
    batch = parse_naver(
        load_sample("naver-stock-discussion-scraper"),
        as_of_utc=AS_OF,
        lookback_days=2,
    )
    rows = [row for row in batch.rows if row["post_id"] == "005930:433204340"]
    assert [row["symbol"] for row in rows] == ["005930.KS", "000660.KS"]
    assert rows[0]["text"] == rows[1]["text"]


def test_naver_naive_timestamp_skips_the_item_instead_of_guessing() -> None:
    item = dict(load_sample("naver-stock-discussion-scraper")[0])
    item["writtenAt"] = "2026-12-02T02:42:02"  # offset stripped
    batch = parse_naver([item], as_of_utc=AS_OF, lookback_days=2)
    assert batch.rows == ()
    assert batch.skipped_invalid == 1


def test_naver_unknown_board_is_skipped() -> None:
    item = dict(load_sample("naver-stock-discussion-scraper")[0])
    item["stockCode"] = "086520"
    batch = parse_naver([item], as_of_utc=AS_OF, lookback_days=2)
    assert batch.rows == ()
    assert batch.skipped_invalid == 1


# --------------------------------------------------------------------------- #
# Telegram
# --------------------------------------------------------------------------- #
def test_telegram_profiles_feed_followers_and_are_not_posts() -> None:
    payload = load_sample("telegram-scraper")
    batch = parse_telegram(payload, as_of_utc=AS_OF, lookback_days=15)

    assert batch.channel_subscribers == {"durov": 9_828_751}
    assert batch.items_seen == 10  # messages only; the profile row is metadata
    # Durov's posts mention no universe ticker, so none of them are attributed.
    assert batch.rows == ()
    assert batch.skipped_no_ticker == 10


def test_telegram_messages_get_followers_engagement_and_stable_ids() -> None:
    payload = load_sample("telegram-scraper")
    profile = [row for row in payload if row.get("rowType") == "profile"]
    message = next(row for row in payload if row.get("rowType") == "message")
    message = dict(message, messageId=990001, text="삼성전자 3분기 실적 발표")

    batch = parse_telegram(profile + [message], as_of_utc=AS_OF, lookback_days=15)

    assert len(batch.rows) == 1
    row = batch.rows[0]
    assert row["source"] == "telegram"
    assert row["post_id"] == "durov/990001"
    assert row["symbol"] == "005930.KS"
    assert row["author_followers"] == 9_828_751
    assert row["author_id"] == "durov"
    assert row["likes"] == 34_630  # totalReactions
    assert row["views"] == 725_000
    assert row["replies"] is None  # commentCount was null
    assert row["published_at"] == datetime(2026, 11, 30, 21, 53, 5, tzinfo=UTC)
    assert row["url"] == "https://t.me/durov/579"
    assert row["language"] is None


def test_telegram_message_without_ticker_is_skipped() -> None:
    payload = load_sample("telegram-scraper")
    batch = parse_telegram(payload, as_of_utc=AS_OF, lookback_days=1)
    assert batch.rows == ()
    assert batch.skipped_out_of_window == 10


# --------------------------------------------------------------------------- #
# Actor execution
# --------------------------------------------------------------------------- #
class _FakeDataset:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self._items = items

    def iterate_items(self):
        return iter(self._items)


class _FakeRun:
    def __init__(self, run_id: str, status: str, dataset_id: str | None) -> None:
        self.id = run_id
        self.status = status
        self.status_message = None
        self.default_dataset_id = dataset_id


class _FakeRunClient:
    def __init__(self, run: _FakeRun) -> None:
        self._run = run

    def wait_for_finish(self, **_kwargs: Any) -> _FakeRun:
        return self._run


class _FakeActorClient:
    def __init__(self, client: "_FakeClient", actor_id: str) -> None:
        self._client = client
        self._actor_id = actor_id

    def call(self, *, run_input: dict[str, Any], **_kwargs: Any) -> _FakeRun:
        self._client.calls.append((self._actor_id, run_input))
        return self._client.runs[self._actor_id]


class _FakeClient:
    def __init__(
        self,
        runs: dict[str, _FakeRun],
        datasets: dict[str, list[dict[str, Any]]],
    ) -> None:
        self.runs = runs
        self.datasets = datasets
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def actor(self, actor_id: str) -> _FakeActorClient:
        return _FakeActorClient(self, actor_id)

    def run(self, run_id: str) -> _FakeRunClient:
        return _FakeRunClient(self.runs[run_id])

    def dataset(self, dataset_id: str) -> _FakeDataset:
        return _FakeDataset(self.datasets[dataset_id])


def test_run_actor_returns_dataset_items() -> None:
    client = _FakeClient({"act": _FakeRun("run-1", "SUCCEEDED", "ds-1")}, {"ds-1": [{"a": 1}]})
    result = run_actor(client, "act", {"x": 1})
    assert result.run_id == "run-1"
    assert result.status == "SUCCEEDED"
    assert result.items == ({"a": 1},)


def test_failed_run_raises_instead_of_returning_mock_data() -> None:
    client = _FakeClient({"act": _FakeRun("run-1", "FAILED", "ds-1")}, {"ds-1": []})
    with pytest.raises(RuntimeError, match="status 'FAILED'"):
        run_actor(client, "act", {})


def test_missing_dataset_id_raises() -> None:
    client = _FakeClient({"act": _FakeRun("run-1", "SUCCEEDED", None)}, {})
    with pytest.raises(RuntimeError, match="default_dataset_id"):
        run_actor(client, "act", {})


def test_unfinished_run_times_out_instead_of_blocking_forever() -> None:
    client = _FakeClient({"act": _FakeRun("run-1", "RUNNING", "ds-1")}, {"ds-1": []})
    with pytest.raises(RuntimeError, match="did not finish"):
        run_actor(client, "act", {}, max_wait=timedelta(0))


# --------------------------------------------------------------------------- #
# End-to-end upsert
# --------------------------------------------------------------------------- #
def test_ingest_social_writes_multi_ticker_rows() -> None:
    conn = init_db(":memory:")
    try:
        client = _FakeClient(
            {
                LIHKG_ACTOR_ID: _FakeRun("run-lihkg", "SUCCEEDED", "ds-lihkg"),
                NAVER_ACTOR_ID: _FakeRun("run-naver", "SUCCEEDED", "ds-naver"),
            },
            {
                "ds-lihkg": load_sample("lihkg-scraper-en"),
                "ds-naver": load_sample("naver-stock-discussion-scraper"),
            },
        )
        reports = ingest_social(
            conn,
            sources=("lihkg", "naver"),
            as_of_utc=AS_OF,
            lookback_days=45,
            client=client,
        )

        assert reports["lihkg"].rows_written == 5
        assert reports["naver"].rows_written == 11
        assert reports["naver"].by_symbol == {"005930.KS": 10, "000660.KS": 1}

        stored = conn.execute(
            "SELECT symbol, count(*) FROM raw_posts GROUP BY symbol ORDER BY symbol"
        ).fetchall()
        assert stored == [("000660.KS", 1), ("005930.KS", 10), ("0700.HK", 5)]

        # Re-running against the same payload must not duplicate rows.
        ingest_social(
            conn,
            sources=("lihkg", "naver"),
            as_of_utc=AS_OF,
            lookback_days=45,
            client=client,
        )
        total = conn.execute("SELECT count(*) FROM raw_posts").fetchone()[0]
        assert total == 16
    finally:
        conn.close()


def test_ingest_social_skips_sources_with_no_selected_exchange() -> None:
    conn = init_db(":memory:")
    try:
        client = _FakeClient({}, {})
        reports = ingest_social(
            conn,
            sources=("naver",),
            as_of_utc=AS_OF,
            lookback_days=10,
            symbols=["0700.HK"],
            client=client,
        )
        assert reports == {}
        assert client.calls == []
    finally:
        conn.close()


def test_ingest_social_rejects_unknown_source() -> None:
    conn = init_db(":memory:")
    try:
        with pytest.raises(ValueError, match="Unknown social source"):
            ingest_social(conn, sources=("weibo",), client=_FakeClient({}, {}))
    finally:
        conn.close()


def test_social_window_is_strict_about_the_upper_bound() -> None:
    message = next(
        row
        for row in load_sample("telegram-scraper")
        if row.get("rowType") == "message"
    )
    message = dict(message, text="삼성전자", messageId=1)
    published = datetime(2026, 11, 30, 21, 53, 5, tzinfo=UTC)

    exactly = parse_telegram([message], as_of_utc=published, lookback_days=1)
    assert len(exactly.rows) == 1

    just_after = parse_telegram(
        [message], as_of_utc=published - timedelta(microseconds=1), lookback_days=1
    )
    assert just_after.rows == ()
    assert just_after.skipped_out_of_window == 1
