"""Exa news ingestion, one search per universe ticker.

Exa returns ``Result`` objects whose ``published_date`` is a string that is
sometimes missing and sometimes a bare calendar date (``2026-12-01``). A missing
timezone means the publication instant is genuinely unknown, and guessing
``00:00:00Z`` would let an article that was published at 23:00 local time leak
into a bar that had already closed. Such results are skipped, logged, and counted
in :class:`NewsBatch` instead of being repaired.

Rows are attributed to the searched ticker **plus** any other universe ticker the
headline/body names, matching the ``news_articles`` primary key
``(article_id, symbol)``.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlparse

import duckdb

from ..storage.writers import upsert_rows
from ..time_utils import ensure_utc, utc_now
from ..universe import ASSETS, ASSETS_BY_SYMBOL, AssetSpec
from .ticker_matcher import match_tickers

__all__ = [
    "DEFAULT_LOOKBACK_DAYS",
    "DEFAULT_NUM_RESULTS",
    "MAX_TEXT_CHARACTERS",
    "NewsBatch",
    "NewsIngestReport",
    "build_query",
    "ingest_news",
    "normalize_results",
    "search_symbol",
]

LOGGER = logging.getLogger(__name__)

DEFAULT_LOOKBACK_DAYS = 10
DEFAULT_NUM_RESULTS = 15
MAX_TEXT_CHARACTERS = 2500

_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")

#: Exa normalizes pages that only expose a calendar date to exact midnight UTC.
#: Measured on the live API (2026-12-02): one of five results for a 0700.HK query
#: came back as ``2026-12-01T00:00:00.000Z``. That instant is fabricated -- the
#: article could have appeared at any time that day -- so it is rejected exactly
#: like a date-only string. A real local midnight (``+09:00``) is left alone,
#: because the offset makes the instant genuine.
_MIDNIGHT_UTC = re.compile(
    r"^\d{4}-\d{2}-\d{2}T00:00:00(?:\.0+)?(?:Z|\+00:00)$", re.IGNORECASE
)

_UNIVERSE_ORDER = {asset.symbol: index for index, asset in enumerate(ASSETS)}


@dataclass(frozen=True)
class NewsBatch:
    """Normalized news rows plus the results that had to be skipped."""

    rows: tuple[dict[str, Any], ...]
    results_seen: int
    skipped_missing_timestamp: int
    skipped_date_only: int
    skipped_out_of_window: int
    skipped_invalid: int


@dataclass(frozen=True)
class NewsIngestReport:
    """Per-ticker news coverage for one ingest call."""

    items_seen: int
    rows_written: int
    skipped_missing_timestamp: int
    skipped_date_only: int
    skipped_out_of_window: int
    skipped_invalid: int
    by_symbol: Mapping[str, int] = field(default_factory=dict)


def build_query(asset: AssetSpec) -> str:
    """Search string for one ticker: both names plus the exchange-qualified code."""
    suffix = "HK" if asset.exchange.value == "HKEX" else "KS"
    return (
        f"{asset.name_en} {asset.local_code}.{suffix} {asset.name_local} "
        "stock news"
    )


def _parse_published_date(value: Any, *, url: str) -> tuple[datetime | None, str]:
    """Return ``(instant, reason)`` where ``reason`` is ``ok`` when parsed.

    ``reason`` distinguishes a missing date from a date-only/midnight placeholder
    so the caller can report both counts separately instead of lumping them into
    one "skipped" bucket.
    """
    if value is None:
        LOGGER.warning("exa: skipping %s because published_date is missing.", url)
        return None, "missing"
    if not isinstance(value, str):
        LOGGER.warning(
            "exa: skipping %s because published_date %r is not a string.", url, value
        )
        return None, "invalid"
    raw = value.strip()
    if not raw:
        LOGGER.warning("exa: skipping %s because published_date is blank.", url)
        return None, "missing"
    if _DATE_ONLY.match(raw):
        LOGGER.warning(
            "exa: skipping %s because published_date %r is date-only (no clock "
            "time, so the UTC instant cannot be reconstructed).",
            url,
            value,
        )
        return None, "date_only"
    if _MIDNIGHT_UTC.match(raw):
        LOGGER.warning(
            "exa: skipping %s because published_date %r is exact midnight UTC, "
            "which Exa uses for pages that only expose a calendar date; the real "
            "publication instant is unknown.",
            url,
            value,
        )
        return None, "date_only"
    try:
        return ensure_utc(raw), "ok"
    except (TypeError, ValueError) as exc:
        LOGGER.warning(
            "exa: skipping %s because published_date %r has no usable UTC offset (%s).",
            url,
            value,
            exc,
        )
        return None, "invalid"


def _text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _raw_payload(result: Any) -> dict[str, Any]:
    """JSON-safe snapshot of the Exa result.

    ``exa_py`` ``Result`` objects are dataclasses and cannot be handed to
    ``json.dumps``, so the evidence fields are copied explicitly.
    """
    return {
        "id": getattr(result, "id", None),
        "url": getattr(result, "url", None),
        "title": getattr(result, "title", None),
        "published_date": getattr(result, "published_date", None),
        "author": getattr(result, "author", None),
        "score": getattr(result, "score", None),
    }


def normalize_results(
    results: Iterable[Any],
    *,
    asset: AssetSpec,
    query: str,
    as_of_utc: datetime | str,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    ingested_at: datetime | str | None = None,
) -> NewsBatch:
    """Convert Exa results for ``asset`` into ``news_articles`` rows.

    ``results`` may be ``exa_py`` ``Result`` objects or any object with the same
    attributes, which keeps the golden tests independent of the SDK.
    """
    if lookback_days <= 0:
        raise ValueError(f"lookback_days must be positive, got {lookback_days}.")
    as_of = ensure_utc(as_of_utc)
    stamp = ensure_utc(ingested_at) if ingested_at is not None else utc_now()
    window_start = as_of - timedelta(days=lookback_days)

    rows: list[dict[str, Any]] = []
    seen = 0
    skipped_missing = skipped_date_only = skipped_window = skipped_invalid = 0

    for result in results:
        seen += 1
        url = _text(getattr(result, "url", None))
        if url is None:
            LOGGER.warning("exa: skipping a result without a URL (query %r).", query)
            skipped_invalid += 1
            continue

        published_at, reason = _parse_published_date(
            getattr(result, "published_date", None), url=url
        )
        if published_at is None:
            if reason == "date_only":
                skipped_date_only += 1
            elif reason == "missing":
                skipped_missing += 1
            else:
                skipped_invalid += 1
            continue
        if not (window_start <= published_at <= as_of):
            skipped_window += 1
            continue

        title = _text(getattr(result, "title", None))
        text = _text(getattr(result, "text", None))
        haystack = "\n".join(part for part in (title, text) if part)
        symbols = {asset.symbol, *match_tickers(haystack)}

        article_id = hashlib.sha1(url.encode("utf-8")).hexdigest()[:24]
        source_name = urlparse(url).netloc or None
        author = _text(getattr(result, "author", None))
        exa_score = _score(getattr(result, "score", None))
        payload = _raw_payload(result)

        for symbol in sorted(symbols, key=_universe_rank):
            rows.append(
                {
                    "article_id": article_id,
                    "symbol": symbol,
                    "exchange": ASSETS_BY_SYMBOL[symbol].exchange.value,
                    "title": title,
                    "url": url,
                    "source_name": source_name,
                    "author": author,
                    "summary": None,
                    "text": text,
                    "published_at": published_at,
                    "ingested_at": stamp,
                    "exa_score": exa_score,
                    "search_query": query,
                    "raw_payload": payload,
                }
            )

    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        deduped.setdefault((row["article_id"], row["symbol"]), row)

    return NewsBatch(
        rows=tuple(deduped.values()),
        results_seen=seen,
        skipped_missing_timestamp=skipped_missing,
        skipped_date_only=skipped_date_only,
        skipped_out_of_window=skipped_window,
        skipped_invalid=skipped_invalid,
    )


def _universe_rank(symbol: str) -> int:
    return _UNIVERSE_ORDER[symbol]


def search_symbol(
    exa: Any,
    asset: AssetSpec,
    *,
    as_of_utc: datetime | str,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    num_results: int = DEFAULT_NUM_RESULTS,
) -> tuple[str, list[Any]]:
    """Run one Exa search for ``asset``; return the query and raw results."""
    if lookback_days <= 0:
        raise ValueError(f"lookback_days must be positive, got {lookback_days}.")
    if num_results <= 0:
        raise ValueError(f"num_results must be positive, got {num_results}.")
    as_of = ensure_utc(as_of_utc)
    window_start = as_of - timedelta(days=lookback_days)
    query = build_query(asset)
    response = exa.search(
        query,
        num_results=num_results,
        start_published_date=window_start.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        end_published_date=as_of.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        contents={"text": {"max_characters": MAX_TEXT_CHARACTERS}},
    )
    return query, list(getattr(response, "results", None) or [])


def _resolve_symbols(symbols: Collection[str] | None) -> tuple[str, ...]:
    if symbols is None:
        return tuple(asset.symbol for asset in ASSETS)
    selected = tuple(symbols)
    unknown = sorted(set(selected) - ASSETS_BY_SYMBOL.keys())
    if unknown:
        raise ValueError(f"Unknown ticker(s) {unknown}; not in the HengSeng universe.")
    return selected


def ingest_news(
    conn: duckdb.DuckDBPyConnection,
    *,
    as_of_utc: datetime | str | None = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    symbols: Collection[str] | None = None,
    num_results: int = DEFAULT_NUM_RESULTS,
    exa: Any = None,
) -> NewsIngestReport:
    """Search, normalize and upsert news for every selected ticker.

    ``exa`` is an ``exa_py.Exa`` instance; it is built from ``EXA_API_KEY`` when
    omitted so tests can inject a stub.
    """
    if lookback_days <= 0:
        raise ValueError(f"lookback_days must be positive, got {lookback_days}.")
    as_of = ensure_utc(as_of_utc) if as_of_utc is not None else utc_now()
    stamp = utc_now()
    selected = _resolve_symbols(symbols)

    if exa is None:
        from exa_py import Exa  # imported lazily: network SDK

        from ..config import get_settings

        exa = Exa(get_settings().require_exa_api_key())

    all_rows: list[dict[str, Any]] = []
    seen = skipped_missing = skipped_date_only = skipped_window = skipped_invalid = 0
    for symbol in selected:
        asset = ASSETS_BY_SYMBOL[symbol]
        query, results = search_symbol(
            exa,
            asset,
            as_of_utc=as_of,
            lookback_days=lookback_days,
            num_results=num_results,
        )
        batch = normalize_results(
            results,
            asset=asset,
            query=query,
            as_of_utc=as_of,
            lookback_days=lookback_days,
            ingested_at=stamp,
        )
        seen += batch.results_seen
        skipped_missing += batch.skipped_missing_timestamp
        skipped_date_only += batch.skipped_date_only
        skipped_window += batch.skipped_out_of_window
        skipped_invalid += batch.skipped_invalid
        all_rows.extend(batch.rows)
        LOGGER.info(
            "exa %s: %d results, %d rows (%d date-only, %d out of window).",
            symbol,
            batch.results_seen,
            len(batch.rows),
            batch.skipped_date_only,
            batch.skipped_out_of_window,
        )

    # Two tickers can return the same URL; the upsert conflict key is
    # (article_id, symbol), so collapse exact duplicates across queries too.
    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in all_rows:
        deduped.setdefault((row["article_id"], row["symbol"]), row)
    rows = list(deduped.values())

    written = upsert_rows(conn, "news_articles", rows)
    by_symbol: dict[str, int] = {}
    for row in rows:
        by_symbol[row["symbol"]] = by_symbol.get(row["symbol"], 0) + 1
    return NewsIngestReport(
        items_seen=seen,
        rows_written=written,
        skipped_missing_timestamp=skipped_missing,
        skipped_date_only=skipped_date_only,
        skipped_out_of_window=skipped_window,
        skipped_invalid=skipped_invalid,
        by_symbol=by_symbol,
    )
