"""Apify payload normalization against the real actor samples in ``samples/``.

The parsers are pure functions over dataset items, so every expectation below is
checked against a payload actually returned by the live actors (see ``samples/``)
or a copy of one with a single field changed to exercise a branch.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from hengseng_agent.ingestion.apify_social import (
    LIHKG_ACTOR_ID,
    LIHKG_LISTING_CATEGORY_IDS,
    LIHKG_LISTING_MAX_ITEMS,
    NAVER_ACTOR_ID,
    TELEGRAM_ACTOR_ID,
    TelegramChannel,
    build_lihkg_input,
    build_lihkg_listing_input,
    build_lihkg_thread_input,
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


def test_lihkg_listing_input_targets_the_finance_board() -> None:
    payload = build_lihkg_listing_input(lookback_days=10)
    assert payload["mode"] == "thread-list"
    # 15 == 財經台, verified live on 2026-12-03.
    assert payload["catIds"] == list(LIHKG_LISTING_CATEGORY_IDS) == ["15"]
    assert payload["dateFrom"] == "10d"
    assert payload["maxItems"] == LIHKG_LISTING_MAX_ITEMS
    assert payload["keywords"] == []
    assert payload["proxyConfiguration"] == {"useApifyProxy": True}


def test_lihkg_thread_input_caps_replies_per_thread() -> None:
    payload = build_lihkg_thread_input(["5000001", " 5000002 ", ""], max_replies=30)
    assert payload["mode"] == "thread"
    assert payload["threadIds"] == ["5000001", "5000002"]
    # Thread mode caps *threads* with maxItems, independently of maxReplies.
    assert payload["maxItems"] == 2
    assert payload["maxReplies"] == 30
    assert payload["catIds"] == []

    with pytest.raises(ValueError, match="at least one thread id"):
        build_lihkg_thread_input([])
    with pytest.raises(ValueError, match="max_replies"):
        build_lihkg_thread_input(["1"], max_replies=0)


def test_naver_input_uses_a_korea_time_cutoff() -> None:
    # 2026-12-01T20:00Z is already 12-02 05:00 KST. The field is a Korean
    # calendar date, so the KST conversion gives the exact start of the Korean
    # day. Taking the date from the UTC instant gives 11-21 -- one day *earlier*
    # -- which does not drop posts, it only widens the range the actor pages
    # through (those extra rows are then dropped by the exact-instant filter).
    payload = build_naver_input(
        ["005930", "000660"], as_of_utc="2026-12-01T20:00:00Z", lookback_days=10
    )
    assert payload["stocks"] == ["005930", "000660"]
    assert payload["dateFrom"] == "2026-11-22"
    assert payload["maxResults"] == 150

    utc_cutoff = (ensure_utc("2026-12-01T20:00:00Z") - timedelta(days=10)).date()
    assert utc_cutoff.isoformat() == "2026-11-21"
    assert payload["dateFrom"] > utc_cutoff.isoformat()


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
        build_lihkg_listing_input(lookback_days=0)
    with pytest.raises(ValueError, match="lookback_days"):
        parse_lihkg([], as_of_utc=AS_OF, lookback_days=-1)


# --------------------------------------------------------------------------- #
# LIHKG
# --------------------------------------------------------------------------- #
def _thread(**overrides: Any) -> dict[str, Any]:
    """One thread-mode opening post, shaped exactly like the live actor's row."""
    base: dict[str, Any] = {
        "thread_id": "5000001",
        "title": "騰訊 388 蚊阻力",
        "content": "大家點睇騰訊?",
        "own_text": "大家點睇騰訊?",
        "quoted_author": None,
        "quoted_text": None,
        "author": "發帖者",
        "category": "財經台",
        "reply_count": 2,
        "like_count": 5,
        "dislike_count": 1,
        "created_at": "2026-12-01T02:00:00.000Z",
        "last_reply_at": "2026-12-01T03:00:00.000Z",
        "thread_url": "https://lihkg.com/thread/5000001/page/1",
        "source_mode": "thread",
        "source_query": "5000001",
        "scraped_at": "2026-12-02T00:00:00.000Z",
    }
    base.update(overrides)
    return base


def _reply(
    text: str | None,
    *,
    thread_id: str = "5000001",
    reply_id: str = "abc123",
    floor: int = 2,
    **overrides: Any,
) -> dict[str, Any]:
    """One reply row, shaped exactly like the live actor's row."""
    base: dict[str, Any] = {
        "reply_id": reply_id,
        "thread_id": thread_id,
        "floor": floor,
        "author": "回覆者",
        "content": text,
        "own_text": text,
        "quoted_author": None,
        "quoted_text": None,
        "like_count": 2,
        "dislike_count": 0,
        "created_at": "2026-12-01T02:30:00.000Z",
        "scraped_at": "2026-12-02T00:00:00.000Z",
    }
    base.update(overrides)
    return base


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


def test_lihkg_thread_mode_parses_the_op_and_its_replies() -> None:
    batch = parse_lihkg(
        [
            _thread(),
            _reply("衝呀", reply_id="r1", floor=2),
            _reply("跌到300先算", reply_id="r2", floor=3),
        ],
        as_of_utc=AS_OF,
        lookback_days=10,
    )

    by_post = {row["post_id"]: row for row in batch.rows}
    assert set(by_post) == {"5000001", "5000001:r1", "5000001:r2"}
    assert {row["symbol"] for row in batch.rows} == {"0700.HK"}

    op = by_post["5000001"]
    assert op["title"] == "騰訊 388 蚊阻力"
    assert op["text"] == "大家點睇騰訊?"
    assert op["replies"] == 2
    assert op["likes"] == 5
    assert op["dislikes"] == 1
    assert op["url"] == "https://lihkg.com/thread/5000001/page/1"
    assert op["published_at"] == datetime(2026, 12, 1, 2, 0, tzinfo=UTC)

    r1 = by_post["5000001:r1"]
    assert r1["title"] is None  # the thread title lives on the OP row only
    assert r1["text"] == "衝呀"
    assert r1["replies"] is None
    assert r1["likes"] == 2
    assert r1["dislikes"] == 0
    # A reply row has no thread_url of its own; it inherits the thread's.
    assert r1["url"] == "https://lihkg.com/thread/5000001/page/1"
    assert r1["published_at"] == datetime(2026, 12, 1, 2, 30, tzinfo=UTC)
    assert r1["language"] == "zh-HK"
    assert r1["raw_payload"]["reply_id"] == "r1"


def test_reply_inherits_the_only_ticker_its_thread_names() -> None:
    # The reply text names nothing; the thread names exactly one HKEX ticker, so
    # the reply belongs to that ticker's crowd reaction.
    batch = parse_lihkg(
        [_thread(title="騰訊 388 蚊阻力", content=None, own_text=None), _reply("莊家又震倉")],
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert [row["symbol"] for row in batch.rows] == ["0700.HK", "0700.HK"]
    assert batch.skipped_no_ticker == 0


def test_reply_is_not_inherited_from_an_ambiguous_thread() -> None:
    # Two tickers in the title is not evidence about *which* listing the reply
    # discusses, so the reply must match on its own text -- and here it does not.
    batch = parse_lihkg(
        [
            _thread(title="騰訊 阿里巴巴 邊隻好?", content=None, own_text=None),
            _reply("兩隻都買"),
        ],
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    # Only the OP's own two rows survive; the reply has no anchor to inherit.
    assert [row["post_id"] for row in batch.rows] == ["5000001", "5000001"]
    assert [row["symbol"] for row in batch.rows] == ["0700.HK", "9988.HK"]
    assert batch.skipped_no_ticker == 1


def test_reply_on_an_unattributed_thread_needs_its_own_ticker() -> None:
    batch = parse_lihkg(
        [_thread(title="今日港股討論區", content=None, own_text=None), _reply("小米抵買")],
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert [row["post_id"] for row in batch.rows] == ["5000001:abc123"]
    assert [row["symbol"] for row in batch.rows] == ["1810.HK"]
    # The OP itself names no ticker and is counted as such.
    assert batch.skipped_no_ticker == 1


def test_reply_adds_a_cross_mentioned_ticker_to_its_thread_anchor() -> None:
    batch = parse_lihkg(
        [_thread(), _reply("騰訊 同 美團 都跌")],
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    reply_rows = [row for row in batch.rows if row["post_id"] == "5000001:abc123"]
    assert [row["symbol"] for row in reply_rows] == ["0700.HK", "3690.HK"]


def test_quote_only_reply_is_skipped() -> None:
    # The actor sets own_text to "" when a reply is only a quote; inheriting
    # ``content`` there would attribute the quoted person's words to the replier.
    batch = parse_lihkg(
        [
            _thread(),
            _reply(
                "",
                content="引用：騰訊見底未? 我認為未",
                own_text="",
                reply_id="quote-only",
            ),
        ],
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert [row["post_id"] for row in batch.rows] == ["5000001"]
    assert batch.skipped_invalid == 1


def test_reply_outside_the_window_is_dropped_by_its_own_timestamp() -> None:
    batch = parse_lihkg(
        [_thread(), _reply("遲來的回覆", created_at="2026-12-02T12:00:00.001Z")],
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert [row["post_id"] for row in batch.rows] == ["5000001"]
    assert batch.skipped_out_of_window == 1


def test_search_mode_stub_is_replaced_by_the_richer_thread_mode_row() -> None:
    # Search rows carry a title but no body; the thread-mode row for the same id
    # does. Whichever order they arrive in, the stored OP keeps the body.
    stub = _thread(content=None, own_text=None, source_mode="search")
    batch = parse_lihkg(
        [stub, _thread()],
        as_of_utc=AS_OF,
        lookback_days=10,
    )
    assert len(batch.rows) == 1
    assert batch.rows[0]["text"] == "大家點睇騰訊?"


def test_lihkg_source_query_is_not_used_to_attribute_a_thread() -> None:
    # Regression: search mode tags every hit with the keyword that found it, and
    # the old fallback credited that keyword's ticker. LIHKG returns plenty of
    # threads that merely mention a keyword somewhere, so this must be refused.
    item = {
        "thread_id": "9999999",
        "title": "「無人機強國」中國太陽能無人機首飛成功",
        "content": None,
        "own_text": "大家點睇?",
        "created_at": "2026-12-01T03:00:00.000Z",
        "scraped_at": "2026-12-01T03:05:00.000Z",
        "author": "測試",
        "thread_url": "https://lihkg.com/thread/9999999/page/1",
        "like_count": 1,
        "dislike_count": 0,
        "reply_count": 2,
        "source_query": "小米",
    }
    batch = parse_lihkg([item], as_of_utc=AS_OF, lookback_days=10)
    assert batch.rows == ()
    assert batch.skipped_no_ticker == 1


def test_lihkg_missing_scraped_at_substitutes_the_ingest_stamp(
    caplog: pytest.LogCaptureFixture,
) -> None:
    item = _thread()
    del item["scraped_at"]
    stamp = datetime(2026, 12, 2, 1, 0, tzinfo=UTC)

    with caplog.at_level(logging.WARNING):
        batch = parse_lihkg(
            [item], as_of_utc=AS_OF, lookback_days=10, ingested_at=stamp
        )

    assert len(batch.rows) == 1  # the item is kept
    assert batch.rows[0]["scraped_at"] == stamp
    assert "substituting the ingest timestamp" in caplog.text
    assert "skipping item" not in caplog.text


def test_lihkg_unparseable_scraped_at_also_substitutes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stamp = datetime(2026, 12, 2, 1, 0, tzinfo=UTC)
    with caplog.at_level(logging.WARNING):
        batch = parse_lihkg(
            [_thread(scraped_at="昨天")],
            as_of_utc=AS_OF,
            lookback_days=10,
            ingested_at=stamp,
        )
    assert batch.rows[0]["scraped_at"] == stamp
    assert "substituting the ingest timestamp" in caplog.text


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


def test_naver_non_boolean_holder_flag_is_dropped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A string "true" must not be coerced: the BOOLEAN column would take it, and
    # a fabricated verification badge is a data-integrity bug, not a nicety.
    item = dict(load_sample("naver-stock-discussion-scraper")[0])
    item["isHolderVerified"] = "yes"
    with caplog.at_level(logging.WARNING):
        batch = parse_naver([item], as_of_utc=AS_OF, lookback_days=2)

    assert len(batch.rows) == 1
    assert batch.rows[0]["is_holder_verified"] is None
    assert "non-boolean isHolderVerified" in caplog.text


def test_naver_missing_scraped_at_substitutes_the_ingest_stamp(
    caplog: pytest.LogCaptureFixture,
) -> None:
    item = dict(load_sample("naver-stock-discussion-scraper")[0])
    del item["scrapedAt"]
    stamp = datetime(2026, 12, 2, 1, 0, tzinfo=UTC)
    with caplog.at_level(logging.WARNING):
        batch = parse_naver(
            [item], as_of_utc=AS_OF, lookback_days=2, ingested_at=stamp
        )
    assert batch.rows[0]["scraped_at"] == stamp
    assert "substituting the ingest timestamp" in caplog.text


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
        queued = self._client.runs[self._actor_id]
        # A source that needs several runs of the same actor (LIHKG: search,
        # thread-list, thread) queues one run per call, in call order.
        if isinstance(queued, list):
            return queued.pop(0)
        return queued


class _FakeClient:
    def __init__(
        self,
        runs: dict[str, "_FakeRun | list[_FakeRun]"],
        datasets: dict[str, list[dict[str, Any]]],
    ) -> None:
        self.runs = runs
        self.datasets = datasets
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def actor(self, actor_id: str) -> _FakeActorClient:
        return _FakeActorClient(self, actor_id)

    def run(self, run_id: str) -> _FakeRunClient:
        for queued in self.runs.values():
            for candidate in queued if isinstance(queued, list) else [queued]:
                if candidate.id == run_id:
                    return _FakeRunClient(candidate)
        raise KeyError(run_id)

    def dataset(self, dataset_id: str) -> _FakeDataset:
        return _FakeDataset(self.datasets[dataset_id])


class _VanishingRunClient:
    """A poll that returns nothing, i.e. the run object disappeared."""

    def wait_for_finish(self, **_kwargs: Any) -> None:
        return None


class _VanishingClient(_FakeClient):
    def run(self, run_id: str) -> _VanishingRunClient:
        return _VanishingRunClient()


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


def test_run_that_disappears_while_polling_names_the_run_id() -> None:
    # Regression: the error message used ``run.id`` after ``run`` had been
    # rebound to the poll result, so a ``None`` poll crashed with
    # "AttributeError: 'NoneType' object has no attribute 'id'" instead of the
    # intended diagnostic.
    client = _VanishingClient({"act": _FakeRun("run-1", "RUNNING", "ds-1")}, {"ds-1": []})
    with pytest.raises(RuntimeError, match="disappeared while polling") as excinfo:
        run_actor(client, "act", {}, max_wait=timedelta(minutes=1))
    message = str(excinfo.value)
    assert "run-1" in message
    assert "NoneType" not in message


# --------------------------------------------------------------------------- #
# End-to-end upsert
# --------------------------------------------------------------------------- #
def _lihkg_client(sample: list[dict[str, Any]]) -> "_FakeClient":
    return _FakeClient(
        {
            # LIHKG runs search -> thread-list -> thread, in that order.
            LIHKG_ACTOR_ID: [
                _FakeRun("run-lihkg-search", "SUCCEEDED", "ds-lihkg"),
                _FakeRun("run-lihkg-list", "SUCCEEDED", "ds-lihkg"),
                _FakeRun("run-lihkg-thread", "SUCCEEDED", "ds-lihkg"),
            ],
            NAVER_ACTOR_ID: _FakeRun("run-naver", "SUCCEEDED", "ds-naver"),
        },
        {
            "ds-lihkg": sample,
            "ds-naver": load_sample("naver-stock-discussion-scraper"),
        },
    )


def test_ingest_social_writes_multi_ticker_rows() -> None:
    conn = init_db(":memory:")
    try:
        sample = load_sample("lihkg-scraper-en")
        client = _lihkg_client(sample)
        reports = ingest_social(
            conn,
            sources=("lihkg", "naver"),
            as_of_utc=AS_OF,
            lookback_days=45,
            client=client,
        )

        assert reports["lihkg"].rows_written == 5
        assert reports["lihkg"].run_ids == (
            "run-lihkg-search",
            "run-lihkg-list",
            "run-lihkg-thread",
        )
        assert reports["naver"].rows_written == 11
        assert reports["naver"].by_symbol == {"005930.KS": 10, "000660.KS": 1}

        stored = conn.execute(
            "SELECT symbol, count(*) FROM raw_posts GROUP BY symbol ORDER BY symbol"
        ).fetchall()
        assert stored == [("000660.KS", 1), ("005930.KS", 10), ("0700.HK", 5)]

        # Re-running against the same payload must not duplicate rows. A fresh
        # client is used because the fake consumes one queued run per LIHKG call.
        ingest_social(
            conn,
            sources=("lihkg", "naver"),
            as_of_utc=AS_OF,
            lookback_days=45,
            client=_lihkg_client(sample),
        )
        total = conn.execute("SELECT count(*) FROM raw_posts").fetchone()[0]
        assert total == 16
    finally:
        conn.close()


def test_ingest_social_lihkg_runs_search_listing_then_thread_mode() -> None:
    conn = init_db(":memory:")
    searching = [
        _thread(
            thread_id="6000001",
            title="騰訊 388 蚊阻力",
            content=None,
            own_text=None,
            source_mode="search",
        ),
        _thread(
            thread_id="6000002",
            title="今日港股討論區",
            content=None,
            own_text=None,
            source_mode="search",
        ),
    ]
    listing = [
        _thread(
            thread_id="6000002",
            title="今日港股討論區",
            content=None,
            own_text=None,
            source_mode="thread-list",
        ),
        _thread(
            thread_id="6000003",
            title="美股認真討論區",
            content=None,
            own_text=None,
            source_mode="thread-list",
            last_reply_at="2026-11-25T03:00:00.000Z",
        ),
    ]
    threaded = [
        _thread(thread_id="6000001"),
        _reply("衝呀", thread_id="6000001", reply_id="r1"),
        _thread(
            thread_id="6000002",
            title="今日港股討論區",
            content="大家有咩貨?",
            own_text="大家有咩貨?",
        ),
        _reply("小米抵買", thread_id="6000002", reply_id="r2"),
    ]
    try:
        client = _FakeClient(
            {
                LIHKG_ACTOR_ID: [
                    _FakeRun("run-search", "SUCCEEDED", "ds-search"),
                    _FakeRun("run-list", "SUCCEEDED", "ds-list"),
                    _FakeRun("run-thread", "SUCCEEDED", "ds-thread"),
                ]
            },
            {
                "ds-search": searching,
                "ds-list": listing,
                "ds-thread": threaded,
            },
        )
        reports = ingest_social(
            conn,
            sources=("lihkg",),
            as_of_utc=AS_OF,
            lookback_days=10,
            client=client,
        )

        assert [run_input["mode"] for _, run_input in client.calls] == [
            "search",
            "thread-list",
            "thread",
        ]
        thread_call = client.calls[2][1]
        # Ranked by "title names a ticker" first, then most recently active:
        # 6000001 is the only named thread, then 6000002 (active 03:00) beats
        # 6000003 (last active 11-25).
        assert thread_call["threadIds"] == ["6000001", "6000002", "6000003"]
        assert thread_call["maxItems"] == 3
        assert thread_call["maxReplies"] == 30

        report = reports["lihkg"]
        assert report.run_ids == ("run-search", "run-list", "run-thread")
        # 6000001 OP + its reply (inherited) + 6000002 OP? no: the OP names no
        # ticker, but its reply does -- and the OP row itself is still the
        # richest stub from thread mode, so only the reply is written.
        posts = conn.execute(
            "SELECT post_id, symbol FROM raw_posts WHERE source = 'lihkg' "
            "ORDER BY post_id, symbol"
        ).fetchall()
        assert posts == [
            ("6000001", "0700.HK"),
            ("6000001:r1", "0700.HK"),
            ("6000002:r2", "1810.HK"),
        ]
        assert report.by_symbol == {"0700.HK": 2, "1810.HK": 1}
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


def test_lihkg_thread_candidates_caps_unnamed_padding() -> None:
    from hengseng_agent.ingestion.apify_social import _lihkg_thread_candidates

    discovery = [
        [
            {
                "thread_id": f"unnamed-{idx}",
                "title": f"Generic thread {idx}",
                "last_reply_at": f"2026-12-02T{10 + idx:02d}:00:00Z",
            }
            for idx in range(10)
        ]
        + [
            {
                "thread_id": "named-1",
                "title": "騰訊業績討論",
                "last_reply_at": "2026-12-01T00:00:00Z",
            }
        ]
    ]
    selected = _lihkg_thread_candidates(
        discovery, hkex_scope=frozenset({"0700.HK"}), limit=25, max_unnamed=3
    )
    assert selected[0] == "named-1"
    assert len(selected) == 4
