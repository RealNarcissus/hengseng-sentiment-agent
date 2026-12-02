"""Apify social ingestion for LIHKG, Naver Finance and Telegram.

Each source has a *pure* payload parser (``parse_*``) that turns raw actor
dataset items into ``raw_posts`` rows, and a thin runner that calls the actor and
fetches its default dataset. The parsers never touch the network and never
invent values, which is what the golden-sample tests exercise.

Rules that hold for every source:

* Timestamps are parsed through :func:`~hengseng_agent.time_utils.ensure_utc`.
  A naive or malformed timestamp skips that one item with a logged warning and
  an explicit counter; it is never guessed into UTC.
* An item is kept only inside ``[as_of_utc - lookback_days, as_of_utc]``. Items
  published after the cutoff are dropped, which is what keeps the zero-lookahead
  guarantee intact when a run happens to include future-dated rows.
* Attribution uses :func:`~hengseng_agent.ingestion.ticker_matcher.match_tickers`
  and can yield **several** rows for one post (``raw_posts`` is keyed on
  ``(source, post_id, symbol)``). LIHKG is scoped to HKEX and Naver to KRX,
  matching each actor's ``supported_exchanges``.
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
    "LIHKG_SEARCH_KEYWORDS",
    "TELEGRAM_CHANNELS",
    "SocialBatch",
    "SocialIngestReport",
    "TelegramChannel",
    "build_lihkg_input",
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
def build_lihkg_input(keywords: Sequence[str], *, lookback_days: int) -> dict[str, Any]:
    """Search-mode input for ``claude_code_reviewer/lihkg-scraper-en``."""
    _require_positive_days(lookback_days)
    if not keywords:
        raise ValueError("LIHKG needs at least one search keyword.")
    return {
        "mode": "search",
        "keywords": list(keywords),
        "maxItems": LIHKG_MAX_ITEMS_PER_KEYWORD,
        "order": "desc_reply_time",
        "dateFrom": f"{lookback_days}d",
        "aiLabels": False,
        "catIds": [],
        "threadIds": [],
        "threadUrls": [],
        "bulkInput": "",
        "proxyConfiguration": {"useApifyProxy": True},
    }


def build_naver_input(
    stock_codes: Sequence[str], *, as_of_utc: datetime | str, lookback_days: int
) -> dict[str, Any]:
    """Discussion-board input for ``hgservices/naver-stock-discussion-scraper``.

    ``dateFrom`` is a Korea-time calendar date, so the cutoff is shifted to KST
    before the date is taken; computing it in UTC would drop the first nine hours
    of the window.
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

    deadline = _time.monotonic() + max_wait.total_seconds()
    while run.status not in _TERMINAL_RUN_STATUSES:
        if _time.monotonic() >= deadline:
            raise RuntimeError(
                f"Apify run {run.id} for {actor_id!r} did not finish within "
                f"{max_wait} (last status {run.status!r})."
            )
        run = client.run(run.id).wait_for_finish(
            wait_duration=poll_interval,
            timeout=timedelta(minutes=2),
        )
        if run is None:
            raise RuntimeError(
                f"Apify run {run.id} for {actor_id!r} disappeared while polling."
            )

    if run.status != "SUCCEEDED":
        detail = f": {run.status_message}" if run.status_message else ""
        raise RuntimeError(
            f"Apify run {run.id} for {actor_id!r} finished with status "
            f"{run.status!r}{detail}. Refusing to continue without social data."
        )

    dataset_id = getattr(run, "default_dataset_id", None)
    if not dataset_id:
        raise RuntimeError(
            f"Apify run {run.id} for {actor_id!r} succeeded without a "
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
    return ActorRunResult(run_id=run.id, status=run.status, items=tuple(items))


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
    """Keep the first row per ``(source, post_id, symbol)``."""
    seen: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["source"], row["post_id"], row["symbol"])
        if key not in seen:
            seen[key] = row
    return list(seen.values())


def _parse_timestamp(
    value: Any, *, label: str, field_name: str
) -> datetime | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        LOGGER.warning("%s: missing %s; skipping item.", label, field_name)
        return None
    try:
        return ensure_utc(value)
    except (TypeError, ValueError) as exc:
        LOGGER.warning("%s: unparseable %s (%s); skipping item.", label, field_name, exc)
        return None


# --------------------------------------------------------------------------- #
# LIHKG
# --------------------------------------------------------------------------- #
def parse_lihkg(
    items: Iterable[Mapping[str, Any]],
    *,
    as_of_utc: datetime | str,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    ingested_at: datetime | str | None = None,
) -> SocialBatch:
    """Normalize ``lihkg-scraper-en`` search rows into ``raw_posts`` rows.

    LIHKG search mode returns thread listings with ``content``/``own_text``
    usually null, so ``title`` is the primary text. Attribution first uses the
    text, then falls back to a ``source_query`` that itself resolves to a
    universe alias: the search was already scoped to that keyword, so a hit is
    evidence the thread is about the ticker.
    """
    _require_positive_days(lookback_days)
    as_of = ensure_utc(as_of_utc)
    stamp = ensure_utc(ingested_at) if ingested_at is not None else utc_now()
    window_start = _window_start(as_of, lookback_days)
    hkex_scope = frozenset(asset.symbol for asset in assets_for_exchange(ExchangeCode.HKEX))

    rows: list[dict[str, Any]] = []
    seen_items = skipped_window = skipped_no_ticker = skipped_invalid = 0

    for item in items:
        seen_items += 1
        thread_id = item.get("thread_id")
        if thread_id is None or str(thread_id).strip() == "":
            LOGGER.warning("lihkg: item without thread_id; skipping.")
            skipped_invalid += 1
            continue
        thread_id = str(thread_id).strip()
        label = f"lihkg thread {thread_id}"

        published_at = _parse_timestamp(
            item.get("created_at"), label=label, field_name="created_at"
        )
        if published_at is None:
            skipped_invalid += 1
            continue
        if not (window_start <= published_at <= as_of):
            skipped_window += 1
            continue

        title = _optional_text(item.get("title"))
        body = _optional_text(item.get("own_text"), item.get("content"))
        haystack = "\n".join(part for part in (title, body) if part)
        symbols = match_tickers(haystack, symbols=hkex_scope)
        if not symbols:
            anchored = match_tickers(
                _optional_text(item.get("source_query")), symbols=hkex_scope
            )
            if not anchored:
                skipped_no_ticker += 1
                continue
            symbols = anchored
            LOGGER.debug(
                "%s: attributed via source_query %r -> %s.",
                label,
                item.get("source_query"),
                symbols,
            )

        scraped_at = _parse_timestamp(
            item.get("scraped_at"), label=label, field_name="scraped_at"
        ) or stamp
        for symbol in symbols:
            rows.append(
                _post_row(
                    source="lihkg",
                    post_id=thread_id,
                    symbol=symbol,
                    title=title,
                    text=body,
                    author=_optional_text(item.get("author")),
                    url=_optional_text(item.get("thread_url")),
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

        scraped_at = _parse_timestamp(
            item.get("scrapedAt"), label=label, field_name="scrapedAt"
        ) or stamp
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
                    is_holder_verified=(
                        item.get("isHolderVerified")
                        if isinstance(item.get("isHolderVerified"), bool)
                        else None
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

        scraped_at = _parse_timestamp(
            item.get("scrapedAt"), label=label, field_name="scrapedAt"
        ) or stamp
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
            result = run_actor(
                client,
                LIHKG_ACTOR_ID,
                build_lihkg_input(keywords, lookback_days=lookback_days),
            )
            batch = parse_lihkg(
                result.items,
                as_of_utc=as_of,
                lookback_days=lookback_days,
                ingested_at=stamp,
            ).filtered(selected_set)
            run_ids = (result.run_id,)
            LOGGER.info(
                "lihkg: %d keywords, %d items, %d rows, %d out of window, "
                "%d not attributable, %d invalid.",
                len(keywords),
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
