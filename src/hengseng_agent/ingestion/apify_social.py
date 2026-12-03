"""Apify social ingestion for LIHKG, Naver Finance and Telegram.

Each source has a *pure* payload parser (``parse_*``) that turns raw actor
dataset items into ``raw_posts`` rows, and a thin runner that calls the actor and
fetches its default dataset. The parsers never touch the network and never
invent values, which is what the golden-sample tests exercise.

Rules that hold for every source:

* Timestamps are parsed through :func:`~hengseng_agent.time_utils.ensure_utc`.
  A naive or malformed *publication* timestamp skips that one item with a logged
  warning and an explicit counter; it is never guessed into UTC. An unparseable
  *ingest* timestamp (``scraped_at``) is different: that value is metadata, so
  the pipeline substitutes the run's own ingest time, says so in the log, and
  keeps the item.
* An item is kept only inside ``[as_of_utc - lookback_days, as_of_utc]``. Items
  published after the cutoff are dropped, which is what keeps the zero-lookahead
  guarantee intact when a run happens to include future-dated rows.
* Attribution uses :func:`~hengseng_agent.ingestion.ticker_matcher.match_tickers`
  and can yield **several** rows for one post (``raw_posts`` is keyed on
  ``(source, post_id, symbol)``). LIHKG is scoped to HKEX and Naver to KRX,
  matching each actor's ``supported_exchanges``. Nothing is attributed by
  *provenance* -- not the search keyword that found an item, not the query that
  produced the run -- because a search hit is not evidence that the item is about
  the searched ticker.
* Rows are deduplicated on ``(source, post_id, symbol)`` before the upsert,
  because DuckDB's ``ON CONFLICT`` silently collapses duplicates inside one
  statement.

An Apify run that does not end ``SUCCEEDED``, or whose dataset id is missing,
raises ``RuntimeError``. There is no mock-data fallback.
"""

from __future__ import annotations

import logging
import time as _time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import duckdb

from ..storage.writers import upsert_rows
from ..time_utils import ensure_utc, utc_now
from ..universe import (
    ASSETS,
    ASSETS_BY_SYMBOL,
    LIHKG_ACTOR_ID,
    NAVER_ACTOR_ID,
    TELEGRAM_ACTOR_ID,
    ExchangeCode,
    assets_for_exchange,
)
from .ticker_matcher import match_tickers, matched_aliases

__all__ = [
    "DEFAULT_LOOKBACK_DAYS",
    "LIHKG_LISTING_CATEGORY_IDS",
    "LIHKG_MAX_REPLIES",
    "LIHKG_MAX_THREADS",
    "LIHKG_SEARCH_KEYWORDS",
    "TELEGRAM_CHANNELS",
    "SocialBatch",
    "SocialIngestReport",
    "TelegramChannel",
    "build_lihkg_input",
    "build_lihkg_listing_input",
    "build_lihkg_thread_input",
    "build_naver_input",
    "build_telegram_inputs",
    "ingest_social",
    "parse_lihkg",
    "parse_naver",
    "parse_telegram",
    "run_actor",
]

LOGGER = logging.getLogger(__name__)

DEFAULT_LOOKBACK_DAYS = 10

#: LIHKG is searched per keyword ("each keyword runs its own search"), so the
#: list stays short and specific: local name, one alias, one English name.
LIHKG_SEARCH_KEYWORDS: dict[str, tuple[str, ...]] = {
    "0700.HK": ("騰訊", "騰訊控股", "Tencent"),
    "9988.HK": ("阿里巴巴", "阿里", "Alibaba"),
    "3690.HK": ("美團", "Meituan"),
    "1810.HK": ("小米", "Xiaomi"),
    "0981.HK": ("中芯", "中芯國際", "SMIC"),
}

#: ``maxItems`` is per search keyword. 50 keeps a 10-day keyword sweep at a few
#: hundred charged thread listings instead of thousands.
LIHKG_MAX_ITEMS_PER_KEYWORD = 50

#: ``mode="thread-list"`` category ids. Category 15 is 財經台, the board where
#: retail posts about these listings are actually opened (verified live on
#: 2026-12-03: ``catIds=["15"]`` returned rows with ``category == "財經台"``).
#: Search mode only ever surfaces threads whose *title* matched a keyword, so the
#: listing pass is what finds the "今日港股討論區" threads whose replies carry the
#: actual ticker discussion.
LIHKG_LISTING_CATEGORY_IDS: tuple[str, ...] = ("15",)

#: ``maxItems`` for the listing pass: 25 threads × $0.002 is a rounding error
#: next to the thread pass, and 25 recent finance threads per run is plenty.
LIHKG_LISTING_MAX_ITEMS = 25

#: Thread mode bills $0.003 per reply and a hot thread can hold thousands, so
#: replies are capped. 30 is the first page of a busy thread: enough to capture
#: the crowd's reaction without paying for a 900-floor pile-on.
LIHKG_MAX_REPLIES = 30

#: Thread mode bills $0.008 per thread plus replies, so the discovered set is
#: ranked and capped. 25 threads is a few hundred charged rows per run at the
#: ~30-reply cap; raising it buys recall on threads the ranking already judged
#: least ticker-relevant.
LIHKG_MAX_THREADS = 25
LIHKG_MAX_UNNAMED_THREADS = 5

#: ``maxResults`` is per stock. 150 across five boards is ~750 posts and still a
#: cheap run; busier boards would only add retail noise for a 10-day window.
NAVER_MAX_RESULTS_PER_STOCK = 150

KRX_BY_LOCAL_CODE = {
    asset.local_code: asset for asset in assets_for_exchange(ExchangeCode.KRX)
}

_UNIVERSE_ORDER = {asset.symbol: index for index, asset in enumerate(ASSETS)}


@dataclass(frozen=True)
class TelegramChannel:
    """One public Telegram channel with its own message budget."""

    username: str
    exchange: ExchangeCode
    max_messages: int


#: Channel budgets are per channel but the actor takes a single ``maxMessages``
#: per run, so channels are grouped by budget in :func:`build_telegram_inputs`.
#: The three HK news bots are high volume; the KR analyst channels are low.
TELEGRAM_CHANNELS: tuple[TelegramChannel, ...] = (
    TelegramChannel("StockIntelligenceNews", ExchangeCode.HKEX, 400),
    TelegramChannel("rthk_new_c", ExchangeCode.HKEX, 400),
    TelegramChannel("stockbot01", ExchangeCode.HKEX, 400),
    TelegramChannel("meritz_research", ExchangeCode.KRX, 150),
    TelegramChannel("hedgecat0301", ExchangeCode.KRX, 150),
    TelegramChannel("eqmirae", ExchangeCode.KRX, 150),
    TelegramChannel("KISemicon", ExchangeCode.KRX, 150),
    TelegramChannel("moneythemestock", ExchangeCode.KRX, 150),
    TelegramChannel("fastest_info1", ExchangeCode.KRX, 150),
    TelegramChannel("wowtv_official", ExchangeCode.KRX, 150),
)

_TERMINAL_RUN_STATUSES = frozenset(
    {"SUCCEEDED", "FAILED", "TIMING-OUT", "TIMED-OUT", "ABORTED"}
)


@dataclass(frozen=True)
class SocialBatch:
    """Parsed rows plus explicit skip counters for one actor payload."""

    rows: tuple[dict[str, Any], ...]
    items_seen: int
    skipped_out_of_window: int
    skipped_no_ticker: int
    skipped_invalid: int
    channel_subscribers: Mapping[str, int] = field(default_factory=dict)

    def filtered(self, symbols: Collection[str] | None) -> SocialBatch:
        """Drop rows outside ``symbols`` while keeping the skip counters."""
        if symbols is None:
            return self
        scope = set(symbols)
        return SocialBatch(
            rows=tuple(row for row in self.rows if row["symbol"] in scope),
            items_seen=self.items_seen,
            skipped_out_of_window=self.skipped_out_of_window,
            skipped_no_ticker=self.skipped_no_ticker,
            skipped_invalid=self.skipped_invalid,
            channel_subscribers=self.channel_subscribers,
        )


@dataclass(frozen=True)
class SocialIngestReport:
    """What one source produced, including per-symbol coverage."""

    source: str
    items_seen: int
    rows_written: int
    skipped_out_of_window: int
    skipped_no_ticker: int
    skipped_invalid: int
    run_ids: tuple[str, ...]
    by_symbol: Mapping[str, int] = field(default_factory=dict)
    channel_subscribers: Mapping[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Run inputs
# --------------------------------------------------------------------------- #
def _lihkg_base_input() -> dict[str, Any]:
    """Fields every LIHKG mode accepts, so an omitted field is explicit."""
    return {
        "catIds": [],
        "threadIds": [],
        "threadUrls": [],
        "bulkInput": "",
        "keywords": [],
        "aiLabels": False,
        "proxyConfiguration": {"useApifyProxy": True},
    }


def build_lihkg_input(keywords: Sequence[str], *, lookback_days: int) -> dict[str, Any]:
    """Search-mode input for ``claude_code_reviewer/lihkg-scraper-en``."""
    _require_positive_days(lookback_days)
    if not keywords:
        raise ValueError("LIHKG needs at least one search keyword.")
    return {
        **_lihkg_base_input(),
        "mode": "search",
        "keywords": list(keywords),
        "maxItems": LIHKG_MAX_ITEMS_PER_KEYWORD,
        "order": "desc_reply_time",
        "dateFrom": f"{lookback_days}d",
    }


def build_lihkg_listing_input(*, lookback_days: int) -> dict[str, Any]:
    """Thread-list input: the newest 財經台 threads active in the window."""
    _require_positive_days(lookback_days)
    return {
        **_lihkg_base_input(),
        "mode": "thread-list",
        "catIds": list(LIHKG_LISTING_CATEGORY_IDS),
        "maxItems": LIHKG_LISTING_MAX_ITEMS,
        "dateFrom": f"{lookback_days}d",
    }


def build_lihkg_thread_input(
    thread_ids: Sequence[str], *, max_replies: int = LIHKG_MAX_REPLIES
) -> dict[str, Any]:
    """Thread-mode input: full OP body plus the first ``max_replies`` replies."""
    ids = [str(thread_id).strip() for thread_id in thread_ids if str(thread_id).strip()]
    if not ids:
        raise ValueError("LIHKG thread mode needs at least one thread id.")
    if max_replies <= 0:
        raise ValueError(f"max_replies must be positive, got {max_replies}.")
    return {
        **_lihkg_base_input(),
        "mode": "thread",
        "threadIds": ids,
        # Thread mode caps *threads* with maxItems, independently of maxReplies.
        "maxItems": len(ids),
        "maxReplies": max_replies,
    }


def build_naver_input(
    stock_codes: Sequence[str], *, as_of_utc: datetime | str, lookback_days: int
) -> dict[str, Any]:
    """Discussion-board input for ``hgservices/naver-stock-discussion-scraper``.

    ``dateFrom`` is a Korea-time calendar date, so the cutoff is taken from the
    KST calendar conversion of ``as_of_utc``. That yields the exact start of the
    Korean calendar day (e.g. ``2026-11-22``), which is what the board means by
    the field. Taking the date from the UTC instant instead yields one day
    *earlier* (``2026-11-21``) -- it does not drop posts, it only widens the range
    the actor pages through, and those extra rows are discarded here anyway by
    the exact-instant window filter. The KST date is therefore preferred: same
    result, less to pay for.
    """
    _require_positive_days(lookback_days)
    if not stock_codes:
        raise ValueError("Naver needs at least one stock code.")
    as_of = ensure_utc(as_of_utc)
    kst = ZoneInfo("Asia/Seoul")
    date_from = (as_of.astimezone(kst) - timedelta(days=lookback_days)).date()
    return {
        "stocks": list(stock_codes),
        "dateFrom": date_from.isoformat(),
        "maxResults": NAVER_MAX_RESULTS_PER_STOCK,
    }


def build_telegram_inputs(
    channels: Sequence[TelegramChannel], *, lookback_days: int
) -> tuple[dict[str, Any], ...]:
    """One input per distinct ``maxMessages`` budget.

    The actor exposes a single per-run ``maxMessages``, so high-volume news bots
    and slower analyst channels cannot share a run without either overpaying for
    the analyst channels or truncating the news bots.

    ``keywords`` is intentionally left out. Measured on the live actor
    (2026-12-02, ``StockIntelligenceNews``, 80 messages): keyword filtering is not
    a post-hoc filter of the newest page but a paged *search* that keeps walking
    back through history until it has ``maxMessages`` hits. That raises recall for
    the exact strings passed, and silently drops every message that matches an
    alias missing from the list (``삼전``, ``馬化騰``, ``LG엔솔``, ...). Scraping the
    newest ``maxMessages`` and running :func:`match_tickers` locally is a strict
    superset of any keyword list we can keep in sync.
    """
    _require_positive_days(lookback_days)
    if not channels:
        raise ValueError("Telegram needs at least one channel.")
    by_budget: dict[int, list[str]] = {}
    for channel in channels:
        if channel.max_messages <= 0:
            raise ValueError(
                f"Telegram channel {channel.username!r} needs a positive "
                f"max_messages, got {channel.max_messages}."
            )
        by_budget.setdefault(channel.max_messages, []).append(channel.username)
    return tuple(
        {
            "channels": usernames,
            "maxMessages": budget,
            "lastNDays": lookback_days,
            "includeChannelInfo": True,
            "includeComments": False,
            "profileOnly": False,
        }
        for budget, usernames in sorted(by_budget.items())
    )


# --------------------------------------------------------------------------- #
# Actor execution
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ActorRunResult:
    """Dataset items plus the run identity they came from."""

    run_id: str
    status: str
    items: tuple[dict[str, Any], ...]


def run_actor(
    client: Any,
    actor_id: str,
    run_input: Mapping[str, Any],
    *,
    max_wait: timedelta = timedelta(minutes=25),
    poll_interval: timedelta = timedelta(seconds=20),
) -> ActorRunResult:
    """Run ``actor_id`` to completion and return its default dataset items.

    ``ApifyClient.actor(...).call`` returns an ``apify_client._models.Run``
    (apify-client 3.x, Pydantic), not a dict: ``status`` and
    ``default_dataset_id`` are attributes and the dataset is read with
    ``client.dataset(id).iterate_items()``.
    """
    run = client.actor(actor_id).call(
        run_input=dict(run_input),
        wait_duration=poll_interval,
        timeout=timedelta(minutes=2),
        # The SDK streams the actor's console log by default, which floods a CLI
        # run with hundreds of container lines. Our own per-source summary is the
        # reporting surface; the run id is kept for the Apify console.
        logger=None,
    )
    if run is None:
        raise RuntimeError(f"Apify actor {actor_id!r} returned no run object.")

    # ``run.id`` is read once, before the poll loop replaces ``run``: a poll that
    # returns ``None`` would otherwise crash on ``None.id`` while building the
    # very message that is supposed to explain the disappearance.
    run_id = run.id
    deadline = _time.monotonic() + max_wait.total_seconds()
    while run.status not in _TERMINAL_RUN_STATUSES:
        if _time.monotonic() >= deadline:
            raise RuntimeError(
                f"Apify run {run_id} for {actor_id!r} did not finish within "
                f"{max_wait} (last status {run.status!r})."
            )
        run = client.run(run_id).wait_for_finish(
            wait_duration=poll_interval,
            timeout=timedelta(minutes=2),
        )
        if run is None:
            raise RuntimeError(
                f"Apify run {run_id} for {actor_id!r} disappeared while polling."
            )

    if run.status != "SUCCEEDED":
        detail = f": {run.status_message}" if run.status_message else ""
        raise RuntimeError(
            f"Apify run {run_id} for {actor_id!r} finished with status "
            f"{run.status!r}{detail}. Refusing to continue without social data."
        )

    dataset_id = getattr(run, "default_dataset_id", None)
    if not dataset_id:
        raise RuntimeError(
            f"Apify run {run_id} for {actor_id!r} succeeded without a "
            "default_dataset_id; cannot read its results."
        )

    items: list[dict[str, Any]] = []
    for item in client.dataset(dataset_id).iterate_items():
        if not isinstance(item, Mapping):
            raise RuntimeError(
                f"Apify dataset {dataset_id} yielded a "
                f"{type(item).__name__} instead of an item object."
            )
        items.append(dict(item))
    return ActorRunResult(run_id=run_id, status=run.status, items=tuple(items))


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def _require_positive_days(lookback_days: int) -> None:
    if lookback_days <= 0:
        raise ValueError(f"lookback_days must be positive, got {lookback_days}.")


def _optional_int(value: Any, *, field_name: str, label: str) -> int | None:
    """Coerce an engagement counter, dropping unparseable values loudly.

    Counters are optional metadata, so one malformed cell logs a warning instead
    of aborting a multi-hundred-item batch; ``None`` is written rather than a
    fabricated zero.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        LOGGER.warning("%s: dropping boolean %s=%r.", label, field_name, value)
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        LOGGER.warning("%s: dropping non-integer %s=%r.", label, field_name, value)
        return None
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if text.isdigit():
            return int(text)
    LOGGER.warning("%s: dropping non-numeric %s=%r.", label, field_name, value)
    return None


def _optional_text(*values: Any) -> str | None:
    """First non-blank string among ``values``, stripped."""
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _window_start(as_of: datetime, lookback_days: int) -> datetime:
    return as_of - timedelta(days=lookback_days)


def _post_row(
    *,
    source: str,
    post_id: str,
    symbol: str,
    published_at: datetime,
    scraped_at: datetime,
    title: str | None = None,
    text: str | None = None,
    author: str | None = None,
    author_id: str | None = None,
    author_followers: int | None = None,
    url: str | None = None,
    likes: int | None = None,
    dislikes: int | None = None,
    reposts: int | None = None,
    replies: int | None = None,
    views: int | None = None,
    is_holder_verified: bool | None = None,
    language: str | None = None,
    raw_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one ``raw_posts`` row with a uniform key set.

    ``upsert_rows`` requires every row in a batch to carry the same columns, so
    this helper always emits all of them (``None`` where a source has no value).
    """
    asset = ASSETS_BY_SYMBOL[symbol]
    return {
        "source": source,
        "post_id": post_id,
        "exchange": asset.exchange.value,
        "symbol": symbol,
        "title": title,
        "text": text,
        "author": author,
        "author_id": author_id,
        "author_followers": author_followers,
        "url": url,
        "published_at": published_at,
        "scraped_at": scraped_at,
        "likes": likes,
        "dislikes": dislikes,
        "reposts": reposts,
        "replies": replies,
        "views": views,
        "is_holder_verified": is_holder_verified,
        "language": language,
        "raw_payload": dict(raw_payload) if raw_payload is not None else None,
    }


def _dedupe(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one row per ``(source, post_id, symbol)``, the richest by body."""
    seen: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["source"], row["post_id"], row["symbol"])
        current = seen.get(key)
        # Search and listing mode return a title-only stub for a thread that
        # thread mode returns with its body. Re-assignment keeps the first
        # insertion position, so row order stays stable while the body survives.
        if current is None or len(row["text"] or "") > len(current["text"] or ""):
            seen[key] = row
    return list(seen.values())


def _parse_timestamp(
    value: Any, *, label: str, field_name: str
) -> datetime | None:
    """Parse a *publication* timestamp; ``None`` means "skip this item"."""
    if value is None or (isinstance(value, str) and not value.strip()):
        LOGGER.warning("%s: missing %s; skipping item.", label, field_name)
        return None
    try:
        return ensure_utc(value)
    except (TypeError, ValueError) as exc:
        LOGGER.warning("%s: unparseable %s (%s); skipping item.", label, field_name, exc)
        return None


def _scrape_stamp(value: Any, *, label: str, field_name: str, fallback: datetime) -> datetime:
    """Resolve ``scraped_at``, substituting ``fallback`` (the run's ingest time).

    ``scraped_at`` is observation metadata, not publication time: a missing or
    malformed value must not drop the item. It is replaced by ``fallback``, which
    is exactly what the pipeline knows -- the actor's own scrape happened before
    this run's ingest instant. The log says "substituting", never "skipping",
    because the item is kept.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        LOGGER.warning(
            "%s: missing %s; substituting the ingest timestamp %s.",
            label,
            field_name,
            fallback.isoformat(),
        )
        return fallback
    try:
        return ensure_utc(value)
    except (TypeError, ValueError) as exc:
        LOGGER.warning(
            "%s: unparseable %s (%s); substituting the ingest timestamp %s.",
            label,
            field_name,
            exc,
            fallback.isoformat(),
        )
        return fallback


def _optional_timestamp(value: Any) -> datetime | None:
    """Best-effort UTC parse for ranking only; never logs or raises."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return ensure_utc(value)
    except (TypeError, ValueError):
        return None


def _optional_bool(value: Any, *, field_name: str, label: str) -> bool | None:
    """Coerce a boolean flag, dropping and complaining about anything else."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    LOGGER.warning("%s: dropping non-boolean %s=%r.", label, field_name, value)
    return None


# --------------------------------------------------------------------------- #
# LIHKG
# --------------------------------------------------------------------------- #
def _lihkg_field(item: Mapping[str, Any], name: str) -> str | None:
    """A trimmed string from one payload cell, or ``None`` when blank."""
    value = item.get(name)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _lihkg_body(item: Mapping[str, Any]) -> str | None:
    """The author-written body, with quoted text never counted as theirs.

    The actor sets ``own_text`` to ``""`` when a row is *only* a quote and to
    ``null`` when the row carries no body at all (search and listing mode). The
    difference matters: an empty ``own_text`` means "the author wrote nothing",
    so falling back to ``content`` would import the quoted person's words into
    the replier's own sentiment row. ``content`` is only used when ``own_text``
    is ``None`` or absent.
    """
    own = item.get("own_text")
    if isinstance(own, str):
        return own.strip() or None
    return _optional_text(item.get("content"))


def _lihkg_haystack(item: Mapping[str, Any]) -> str:
    title = _optional_text(item.get("title"))
    body = _lihkg_body(item)
    return "\n".join(part for part in (title, body) if part)


def parse_lihkg(
    items: Iterable[Mapping[str, Any]],
    *,
    as_of_utc: datetime | str,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    ingested_at: datetime | str | None = None,
) -> SocialBatch:
    """Normalize every ``lihkg-scraper-en`` row shape into ``raw_posts`` rows.

    One payload can mix two row shapes, and both are accepted together:

    * **Thread rows** -- search, thread-list, and the opening post of thread mode.
      They carry ``thread_id``/``title``/``reply_count`` and no ``reply_id``;
      ``content``/``own_text`` are null in search and listing mode but populated
      in thread mode. ``post_id`` is the thread id.
    * **Reply rows** -- thread mode only. They carry ``reply_id``/``floor`` and no
      thread metadata. ``post_id`` is ``"<thread_id>:<reply_id>"`` so replies
      never collide with their own thread on ``(source, post_id, symbol)``.

    Attribution is textual only, never by provenance:

    * A thread row gets every HKEX ticker named in its title/body.
    * A reply inherits the thread's ticker **only when the thread resolves to
      exactly one** HKEX ticker, and its own text can still add cross-mentioned
      tickers. A thread naming zero or several tickers gives its replies no
      anchor: "this thread is about HKEX tech" is not evidence about *which*
      listing a given reply discusses, so those replies stand or fall on
      :func:`match_tickers` of their own text.

    ``source_query`` is deliberately ignored. Search mode tags every hit with the
    keyword that found it, which used to let a thread like "中國太陽能無人機首飛"
    inherit 小米 purely because LIHKG's search matched it. Dropping that fallback
    is what makes ``skipped_no_ticker`` an honest recall number.

    Prices and counts come from the payload; nothing is estimated. A missing or
    malformed ``scraped_at`` is replaced by the run's ingest time with a log line
    (see :func:`_scrape_stamp`), because it is observation metadata rather than
    publication time.
    """
    _require_positive_days(lookback_days)
    as_of = ensure_utc(as_of_utc)
    stamp = ensure_utc(ingested_at) if ingested_at is not None else utc_now()
    window_start = _window_start(as_of, lookback_days)
    hkex_scope = frozenset(asset.symbol for asset in assets_for_exchange(ExchangeCode.HKEX))

    materialized = list(items)

    # Pass 1: thread-level context. A reply row has no title or URL of its own,
    # and its attribution depends on how many tickers the *thread* names, so the
    # thread rows are read before any row is emitted.
    thread_urls: dict[str, str] = {}
    best_haystack: dict[str, str] = {}
    for item in materialized:
        thread_id = _lihkg_field(item, "thread_id")
        if thread_id is None or _lihkg_field(item, "reply_id") is not None:
            continue
        url = _optional_text(item.get("thread_url"))
        if url is not None:
            thread_urls.setdefault(thread_id, url)
        haystack = _lihkg_haystack(item)
        # Search rows carry a title but no body; the thread-mode row for the same
        # id carries both. Keep the richest text so the anchor is decided on the
        # most complete evidence available.
        if len(haystack) > len(best_haystack.get(thread_id, "")):
            best_haystack[thread_id] = haystack

    thread_anchors: dict[str, str] = {}
    for thread_id, haystack in best_haystack.items():
        matched = match_tickers(haystack, symbols=hkex_scope)
        if len(matched) == 1:
            thread_anchors[thread_id] = matched[0]

    rows: list[dict[str, Any]] = []
    seen_items = skipped_window = skipped_no_ticker = skipped_invalid = 0

    for item in materialized:
        seen_items += 1
        thread_id = _lihkg_field(item, "thread_id")
        if thread_id is None:
            LOGGER.warning("lihkg: item without thread_id; skipping.")
            skipped_invalid += 1
            continue
        reply_id = _lihkg_field(item, "reply_id")
        is_reply = reply_id is not None
        label = f"lihkg reply {thread_id}:{reply_id}" if is_reply else f"lihkg thread {thread_id}"

        body = _lihkg_body(item)
        if is_reply and body is None:
            # Quote-only or deleted reply: nothing the author wrote, so there is
            # no text to attribute and no sentiment to extract.
            LOGGER.debug("%s: empty own_text; skipping reply.", label)
            skipped_invalid += 1
            continue

        published_at = _parse_timestamp(
            item.get("created_at"), label=label, field_name="created_at"
        )
        if published_at is None:
            skipped_invalid += 1
            continue
        if not (window_start <= published_at <= as_of):
            skipped_window += 1
            continue

        title: str | None = None
        if is_reply:
            symbols_set = set(match_tickers(body, symbols=hkex_scope))
            anchor = thread_anchors.get(thread_id)
            if anchor is not None:
                symbols_set.add(anchor)
            symbols = tuple(sorted(symbols_set, key=_universe_rank))
            post_id = f"{thread_id}:{reply_id}"
            url = thread_urls.get(thread_id)
        else:
            title = _optional_text(item.get("title"))
            symbols = match_tickers(_lihkg_haystack(item), symbols=hkex_scope)
            post_id = thread_id
            url = _optional_text(item.get("thread_url"))

        if not symbols:
            skipped_no_ticker += 1
            continue

        scraped_at = _scrape_stamp(
            item.get("scraped_at"), label=label, field_name="scraped_at", fallback=stamp
        )
        for symbol in symbols:
            rows.append(
                _post_row(
                    source="lihkg",
                    post_id=post_id,
                    symbol=symbol,
                    title=title,
                    text=body,
                    author=_optional_text(item.get("author")),
                    url=url,
                    published_at=published_at,
                    scraped_at=scraped_at,
                    likes=_optional_int(
                        item.get("like_count"), field_name="like_count", label=label
                    ),
                    dislikes=_optional_int(
                        item.get("dislike_count"), field_name="dislike_count", label=label
                    ),
                    replies=_optional_int(
                        item.get("reply_count"), field_name="reply_count", label=label
                    ),
                    language="zh-HK",
                    raw_payload=item,
                )
            )

    return SocialBatch(
        rows=tuple(_dedupe(rows)),
        items_seen=seen_items,
        skipped_out_of_window=skipped_window,
        skipped_no_ticker=skipped_no_ticker,
        skipped_invalid=skipped_invalid,
    )


# --------------------------------------------------------------------------- #
# Naver
# --------------------------------------------------------------------------- #
def parse_naver(
    items: Iterable[Mapping[str, Any]],
    *,
    as_of_utc: datetime | str,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    ingested_at: datetime | str | None = None,
) -> SocialBatch:
    """Normalize Naver discussion posts, including cross-mentioned KRX peers.

    ``writtenAt`` carries ``+09:00``; :func:`ensure_utc` converts it to the true
    UTC instant. The board's ``stockCode`` is always attributed, plus any other
    KRX ticker named in the post text.
    """
    _require_positive_days(lookback_days)
    as_of = ensure_utc(as_of_utc)
    stamp = ensure_utc(ingested_at) if ingested_at is not None else utc_now()
    window_start = _window_start(as_of, lookback_days)
    krx_scope = frozenset(asset.symbol for asset in assets_for_exchange(ExchangeCode.KRX))

    rows: list[dict[str, Any]] = []
    seen_items = skipped_window = skipped_no_ticker = skipped_invalid = 0

    for item in items:
        seen_items += 1
        stock_code = str(item.get("stockCode") or "").strip()
        post_id = item.get("postId")
        if not stock_code or post_id is None or str(post_id).strip() == "":
            LOGGER.warning("naver: item without stockCode/postId; skipping.")
            skipped_invalid += 1
            continue
        board = KRX_BY_LOCAL_CODE.get(stock_code)
        if board is None:
            LOGGER.warning(
                "naver: stockCode %r is not in the KRX universe; skipping.", stock_code
            )
            skipped_invalid += 1
            continue
        post_id = str(post_id).strip()
        label = f"naver {stock_code}/{post_id}"

        published_at = _parse_timestamp(
            item.get("writtenAt"), label=label, field_name="writtenAt"
        )
        if published_at is None:
            skipped_invalid += 1
            continue
        if not (window_start <= published_at <= as_of):
            skipped_window += 1
            continue

        title = _optional_text(item.get("title"))
        body = _optional_text(item.get("text"))
        haystack = "\n".join(part for part in (title, body) if part)
        mentioned = match_tickers(haystack, symbols=krx_scope)
        symbols = {board.symbol, *mentioned}
        if not mentioned:
            # Attribution rests on the board, not on the text: keep the row, but
            # note it so a board whose posts never name the ticker is visible.
            LOGGER.debug("%s: attributed via board only.", label)

        scraped_at = _scrape_stamp(
            item.get("scrapedAt"), label=label, field_name="scrapedAt", fallback=stamp
        )
        for symbol in sorted(symbols, key=_universe_rank):
            rows.append(
                _post_row(
                    source="naver",
                    post_id=f"{stock_code}:{post_id}",
                    symbol=symbol,
                    title=title,
                    text=body,
                    author=_optional_text(item.get("author")),
                    author_id=_optional_text(item.get("authorProfileId")),
                    url=_optional_text(item.get("url")),
                    published_at=published_at,
                    scraped_at=scraped_at,
                    likes=_optional_int(item.get("likes"), field_name="likes", label=label),
                    dislikes=_optional_int(
                        item.get("dislikes"), field_name="dislikes", label=label
                    ),
                    views=_optional_int(item.get("views"), field_name="views", label=label),
                    is_holder_verified=_optional_bool(
                        item.get("isHolderVerified"),
                        field_name="isHolderVerified",
                        label=label,
                    ),
                    language="ko",
                    raw_payload=item,
                )
            )

    return SocialBatch(
        rows=tuple(_dedupe(rows)),
        items_seen=seen_items,
        skipped_out_of_window=skipped_window,
        skipped_no_ticker=skipped_no_ticker,
        skipped_invalid=skipped_invalid,
    )


# --------------------------------------------------------------------------- #
# Telegram
# --------------------------------------------------------------------------- #
def parse_telegram(
    items: Iterable[Mapping[str, Any]],
    *,
    as_of_utc: datetime | str,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    ingested_at: datetime | str | None = None,
) -> SocialBatch:
    """Normalize Telegram message rows; profile rows only feed follower counts.

    ``rowType == "profile"`` rows carry the exact ``subscribers`` count and are
    mapped onto ``author_followers`` for that channel's messages. Profile rows
    are never written to ``raw_posts``: they have no publication time and are not
    posts. Messages that mention no universe ticker are dropped as noise, which
    is most of a general-news channel.
    """
    _require_positive_days(lookback_days)
    as_of = ensure_utc(as_of_utc)
    stamp = ensure_utc(ingested_at) if ingested_at is not None else utc_now()
    window_start = _window_start(as_of, lookback_days)

    materialized = [item for item in items]
    subscribers: dict[str, int] = {}
    for item in materialized:
        if item.get("rowType") != "profile":
            continue
        username = _optional_text(item.get("username"))
        count = _optional_int(
            item.get("subscribers"),
            field_name="subscribers",
            label=f"telegram profile {username}",
        )
        if username and count is not None:
            subscribers[username.lower()] = count

    rows: list[dict[str, Any]] = []
    skipped_window = skipped_no_ticker = skipped_invalid = 0
    messages = 0

    for item in materialized:
        if item.get("rowType") != "message":
            continue
        messages += 1
        channel = _optional_text(item.get("channelUsername")) or ""
        message_id = item.get("messageId")
        if not channel or message_id is None:
            LOGGER.warning("telegram: message without channelUsername/messageId; skipping.")
            skipped_invalid += 1
            continue
        channel = channel.lower()
        post_id = f"{channel}/{message_id}"
        label = f"telegram {post_id}"

        published_at = _parse_timestamp(
            item.get("date"), label=label, field_name="date"
        )
        if published_at is None:
            skipped_invalid += 1
            continue
        if not (window_start <= published_at <= as_of):
            skipped_window += 1
            continue

        text = _optional_text(item.get("text"))
        symbols = match_tickers(text)
        if not symbols:
            skipped_no_ticker += 1
            continue
        LOGGER.debug("%s: matched %s via %s.", label, symbols, matched_aliases(text))

        scraped_at = _scrape_stamp(
            item.get("scrapedAt"), label=label, field_name="scrapedAt", fallback=stamp
        )
        for symbol in symbols:
            rows.append(
                _post_row(
                    source="telegram",
                    post_id=post_id,
                    symbol=symbol,
                    text=text,
                    author=_optional_text(item.get("author"), item.get("channelTitle")),
                    author_id=channel,
                    author_followers=subscribers.get(channel),
                    url=_optional_text(item.get("url")),
                    published_at=published_at,
                    scraped_at=scraped_at,
                    likes=_optional_int(
                        item.get("totalReactions"), field_name="totalReactions", label=label
                    ),
                    replies=_optional_int(
                        item.get("commentCount"), field_name="commentCount", label=label
                    ),
                    views=_optional_int(item.get("views"), field_name="views", label=label),
                    raw_payload=item,
                )
            )

    return SocialBatch(
        rows=tuple(_dedupe(rows)),
        items_seen=messages,
        skipped_out_of_window=skipped_window,
        skipped_no_ticker=skipped_no_ticker,
        skipped_invalid=skipped_invalid,
        channel_subscribers=subscribers,
    )


def _universe_rank(symbol: str) -> int:
    return _UNIVERSE_ORDER[symbol]


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _resolve_symbols(
    symbols: Collection[str] | None,
) -> tuple[str, ...]:
    if symbols is None:
        return tuple(asset.symbol for asset in ASSETS)
    selected = tuple(symbols)
    unknown = sorted(set(selected) - ASSETS_BY_SYMBOL.keys())
    if unknown:
        raise ValueError(f"Unknown ticker(s) {unknown}; not in the HengSeng universe.")
    return selected


def _report(
    source: str, batch: SocialBatch, written: int, run_ids: Sequence[str]
) -> SocialIngestReport:
    by_symbol: dict[str, int] = {}
    for row in batch.rows:
        by_symbol[row["symbol"]] = by_symbol.get(row["symbol"], 0) + 1
    return SocialIngestReport(
        source=source,
        items_seen=batch.items_seen,
        rows_written=written,
        skipped_out_of_window=batch.skipped_out_of_window,
        skipped_no_ticker=batch.skipped_no_ticker,
        skipped_invalid=batch.skipped_invalid,
        run_ids=tuple(run_ids),
        by_symbol=by_symbol,
        channel_subscribers=dict(batch.channel_subscribers),
    )


def _lihkg_thread_candidates(
    discovery: Sequence[Sequence[Mapping[str, Any]]],
    *,
    hkex_scope: frozenset[str],
    limit: int = LIHKG_MAX_THREADS,
    max_unnamed: int = LIHKG_MAX_UNNAMED_THREADS,
) -> tuple[str, ...]:
    """Rank the threads worth fetching in full, most informative first.

    Discovery rows only carry a title. A thread whose title already names a
    ticker earns its replies cheaply (the replies inherit the anchor), while
    unnamed 財經台 threads are capped at ``max_unnamed`` so generic market/crypto
    threads do not pad the thread-mode budget unnecessarily.
    """
    ranked: dict[str, tuple[int, float]] = {}
    for items in discovery:
        for item in items:
            thread_id = _lihkg_field(item, "thread_id")
            if thread_id is None or _lihkg_field(item, "reply_id") is not None:
                continue
            named = 1 if match_tickers(_lihkg_haystack(item), symbols=hkex_scope) else 0
            activity = _optional_timestamp(item.get("last_reply_at")) or _optional_timestamp(
                item.get("created_at")
            )
            score = (named, activity.timestamp() if activity is not None else 0.0)
            if score > ranked.get(thread_id, (-1, float("-inf"))):
                ranked[thread_id] = score
    ordered = sorted(ranked.items(), key=lambda entry: entry[1], reverse=True)
    selected: list[str] = []
    unnamed_count = 0
    for thread_id, (named, _) in ordered:
        if not named:
            if unnamed_count >= max_unnamed:
                continue
            unnamed_count += 1
        selected.append(thread_id)
        if len(selected) >= limit:
            break
    return tuple(selected)


def ingest_social(
    conn: duckdb.DuckDBPyConnection,
    *,
    sources: Sequence[str] = ("lihkg", "naver", "telegram"),
    as_of_utc: datetime | str | None = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    symbols: Collection[str] | None = None,
    client: Any = None,
) -> dict[str, SocialIngestReport]:
    """Fetch, parse and upsert social posts for every requested source.

    ``client`` is an ``apify_client.ApifyClient``; it is created from
    ``APIFY_TOKEN`` when omitted so tests can inject one and never touch the
    network.

    LIHKG needs three actor runs because one mode cannot answer both questions:

    ``search``
        Threads whose *title* matched a ticker keyword, within the window.
    ``thread-list``
        The newest 財經台 threads, which search never returns when the title
        names no ticker ("今日港股討論區").
    ``thread``
        The ranked union of those thread ids, fetched in full: the OP body plus
        the first :data:`LIHKG_MAX_REPLIES` replies.

    All three payloads are parsed together. Thread-mode rows are listed first so
    the dedupe on ``(source, post_id, symbol)`` keeps the richer OP row (which
    has a body) instead of the search-mode stub for the same thread.
    """
    _require_positive_days(lookback_days)
    if not sources:
        raise ValueError("ingest_social needs at least one source.")
    unknown_sources = sorted(set(sources) - {"lihkg", "naver", "telegram"})
    if unknown_sources:
        raise ValueError(
            f"Unknown social source(s) {unknown_sources}; expected lihkg, naver, telegram."
        )
    as_of = ensure_utc(as_of_utc) if as_of_utc is not None else utc_now()
    stamp = utc_now()
    selected = _resolve_symbols(symbols)
    selected_set = set(selected)
    selected_exchanges = {ASSETS_BY_SYMBOL[symbol].exchange for symbol in selected}

    if client is None:
        from apify_client import ApifyClient  # imported lazily: network SDK

        from ..config import get_settings

        client = ApifyClient(get_settings().require_apify_token())

    reports: dict[str, SocialIngestReport] = {}
    for source in sources:
        if source == "lihkg":
            assets = [
                asset
                for asset in assets_for_exchange(ExchangeCode.HKEX)
                if asset.symbol in selected_set
            ]
            if not assets:
                continue
            keywords = [
                keyword
                for asset in assets
                for keyword in LIHKG_SEARCH_KEYWORDS.get(asset.symbol, (asset.name_local,))
            ]
            hkex_scope = frozenset(
                asset.symbol for asset in assets_for_exchange(ExchangeCode.HKEX)
            )
            search = run_actor(
                client,
                LIHKG_ACTOR_ID,
                build_lihkg_input(keywords, lookback_days=lookback_days),
            )
            listing = run_actor(
                client,
                LIHKG_ACTOR_ID,
                build_lihkg_listing_input(lookback_days=lookback_days),
            )
            run_ids = [search.run_id, listing.run_id]
            thread_ids = _lihkg_thread_candidates(
                (listing.items, search.items), hkex_scope=hkex_scope
            )
            items: list[dict[str, Any]] = []
            if thread_ids:
                threads = run_actor(
                    client, LIHKG_ACTOR_ID, build_lihkg_thread_input(thread_ids)
                )
                run_ids.append(threads.run_id)
                items.extend(threads.items)
            items.extend(search.items)
            items.extend(listing.items)
            batch = parse_lihkg(
                items,
                as_of_utc=as_of,
                lookback_days=lookback_days,
                ingested_at=stamp,
            ).filtered(selected_set)
            LOGGER.info(
                "lihkg: %d keywords, %d threads in full, %d items, %d rows, "
                "%d out of window, %d not attributable, %d invalid.",
                len(keywords),
                len(thread_ids),
                batch.items_seen,
                len(batch.rows),
                batch.skipped_out_of_window,
                batch.skipped_no_ticker,
                batch.skipped_invalid,
            )
        elif source == "naver":
            assets = [
                asset
                for asset in assets_for_exchange(ExchangeCode.KRX)
                if asset.symbol in selected_set
            ]
            if not assets:
                continue
            result = run_actor(
                client,
                NAVER_ACTOR_ID,
                build_naver_input(
                    [asset.local_code for asset in assets],
                    as_of_utc=as_of,
                    lookback_days=lookback_days,
                ),
            )
            batch = parse_naver(
                result.items,
                as_of_utc=as_of,
                lookback_days=lookback_days,
                ingested_at=stamp,
            ).filtered(selected_set)
            run_ids = (result.run_id,)
            LOGGER.info(
                "naver: %d boards, %d items, %d rows, %d out of window, %d invalid.",
                len(assets),
                batch.items_seen,
                len(batch.rows),
                batch.skipped_out_of_window,
                batch.skipped_invalid,
            )
        else:
            channels = [
                channel
                for channel in TELEGRAM_CHANNELS
                if channel.exchange in selected_exchanges
            ]
            if not channels:
                continue
            items: list[dict[str, Any]] = []
            run_ids = []
            for run_input in build_telegram_inputs(
                channels, lookback_days=lookback_days
            ):
                result = run_actor(client, TELEGRAM_ACTOR_ID, run_input)
                run_ids.append(result.run_id)
                items.extend(result.items)
            batch = parse_telegram(
                items,
                as_of_utc=as_of,
                lookback_days=lookback_days,
                ingested_at=stamp,
            ).filtered(selected_set)
            LOGGER.info(
                "telegram: %d channels, %d messages, %d rows (%d unmatched), "
                "%d out of window, %d invalid.",
                len(channels),
                batch.items_seen,
                len(batch.rows),
                batch.skipped_no_ticker,
                batch.skipped_out_of_window,
                batch.skipped_invalid,
            )

        written = upsert_rows(conn, "raw_posts", batch.rows)
        reports[source] = _report(source, batch, written, run_ids)

    return reports
