"""Causal window queries that align posts and news to a bar close.

The model predicts bar ``t+1`` from the decision instant
``context_bar_close_utc``. Everything a feature sees must therefore be
timestamped at or before that close, and inside the lookback window. Both bounds
are applied in SQL against ``TIMESTAMPTZ`` columns, so the comparison happens in
UTC regardless of the DuckDB session timezone.

Every entry point normalizes its timestamps through
:func:`~hengseng_agent.time_utils.ensure_utc`, so a naive cutoff raises
``ValueError`` instead of being silently interpreted in local time.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import duckdb

from ..time_utils import ensure_utc
from ..universe import ASSETS_BY_SYMBOL

__all__ = ["eligible_window", "fetch_eligible_news", "fetch_eligible_posts"]

_POST_COLUMNS: tuple[str, ...] = (
    "source",
    "post_id",
    "exchange",
    "symbol",
    "title",
    "text",
    "author",
    "author_id",
    "author_followers",
    "url",
    "published_at",
    "scraped_at",
    "likes",
    "dislikes",
    "reposts",
    "replies",
    "views",
    "is_holder_verified",
    "language",
    "raw_payload",
)

_NEWS_COLUMNS: tuple[str, ...] = (
    "article_id",
    "symbol",
    "exchange",
    "title",
    "url",
    "source_name",
    "author",
    "summary",
    "text",
    "published_at",
    "ingested_at",
    "exa_score",
    "search_query",
    "raw_payload",
)


def eligible_window(
    context_bar_close_utc: datetime | str, *, lookback_hours: float
) -> tuple[datetime, datetime]:
    """Return the half-open causal window ``(start, close]`` in UTC.

    The close is inclusive: a post stamped exactly at the bar close was public
    when the bar closed, so it is usable. One microsecond later is not.
    """
    close = ensure_utc(context_bar_close_utc)
    if not isinstance(lookback_hours, (int, float)) or isinstance(lookback_hours, bool):
        raise TypeError(
            f"lookback_hours must be a number, got {type(lookback_hours).__name__}."
        )
    if lookback_hours <= 0:
        raise ValueError(f"lookback_hours must be positive, got {lookback_hours}.")
    return close - timedelta(hours=lookback_hours), close


def _require_symbol(symbol: str) -> str:
    if symbol not in ASSETS_BY_SYMBOL:
        raise ValueError(f"Unknown ticker {symbol!r}; not in the HengSeng universe.")
    return symbol


def _fetch(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    columns: Sequence[str],
    tiebreak: str,
    symbol: str,
    context_bar_close_utc: datetime | str,
    lookback_hours: float,
) -> list[dict[str, Any]]:
    start, close = eligible_window(context_bar_close_utc, lookback_hours=lookback_hours)
    column_sql = ", ".join(f'"{name}"' for name in columns)
    cursor = conn.execute(
        f'SELECT {column_sql} FROM "{table}" '
        "WHERE symbol = ? AND published_at > ? AND published_at <= ? "
        f'ORDER BY published_at, "{tiebreak}"',
        [symbol, start, close],
    )
    names = [description[0] for description in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def fetch_eligible_posts(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    context_bar_close_utc: datetime | str,
    *,
    lookback_hours: float,
) -> list[dict[str, Any]]:
    """Posts usable for predicting the bar after ``context_bar_close_utc``.

    Strictly ``published_at <= context_bar_close_utc`` and strictly
    ``published_at > close - lookback_hours``. ``raw_payload`` comes back as a
    JSON string, exactly as DuckDB stores it.
    """
    return _fetch(
        conn,
        "raw_posts",
        _POST_COLUMNS,
        "post_id",
        _require_symbol(symbol),
        context_bar_close_utc,
        lookback_hours,
    )


def fetch_eligible_news(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    context_bar_close_utc: datetime | str,
    *,
    lookback_hours: float,
) -> list[dict[str, Any]]:
    """News articles usable for predicting the bar after ``context_bar_close_utc``.

    Same strict UTC gate as :func:`fetch_eligible_posts`.
    """
    return _fetch(
        conn,
        "news_articles",
        _NEWS_COLUMNS,
        "article_id",
        _require_symbol(symbol),
        context_bar_close_utc,
        lookback_hours,
    )
