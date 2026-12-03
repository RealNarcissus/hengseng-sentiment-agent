"""Causal window queries that align posts and news to a bar close.

The model predicts bar ``t+1`` from the decision instant
``context_bar_close_utc``. Everything a feature sees must therefore be
timestamped at or before that close, and inside the lookback window. Both bounds
are applied in SQL against ``TIMESTAMPTZ`` columns, so the comparison happens in
UTC regardless of the DuckDB session timezone.

Two separate clocks exist in ``raw_posts`` and only one of them is a publication
time:

``published_at``
    When the author posted. This is what decides bar membership.
``scraped_at``
    When *we* observed the row -- and engagement (``likes``, ``dislikes``,
    ``reposts``, ``replies``, ``views``), author metadata (``author_followers``)
    and ``is_holder_verified`` are snapshots taken at that moment. A thread
    opened at Monday 09:00 and scraped on Friday carries Friday's like count, and
    reading it while predicting Monday's 10:00 bar injects four days of viral
    reaction into a bar that could not have seen it.

:func:`fetch_eligible_posts` therefore **masks** every snapshot column to NULL
when ``scraped_at > context_bar_close_utc`` and reports the decision as
``engagement_is_causal``. A post whose publication instant is inside the window
but whose observation instant is not stays eligible as text, with the leaked
engagement removed rather than the whole row dropped: the text really was public
at the close, the counters simply were not measurable yet.

``raw_payload`` is excluded from both fetches by default. It carries actor
annotations (LIHKG's ``ai_sentiment``/``ai_intent``/``ai_relevance``, Exa's
search metadata) that are neither needed by the feature builder nor reviewed for
causality, so it is opt-in via ``include_raw_payload=True``.

Every entry point normalizes its timestamps through
:func:`~hengseng_agent.time_utils.ensure_utc`, so a naive cutoff raises
``ValueError`` instead of being silently interpreted in local time.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import duckdb

from ..time_utils import ensure_utc
from ..universe import ASSETS_BY_SYMBOL

__all__ = ["eligible_window", "fetch_eligible_news", "fetch_eligible_posts"]

#: Columns whose value is a snapshot of the world at ``scraped_at``, not at
#: ``published_at``. Reading them before the observation instant is lookahead.
#: ``reposts`` is included even though no parser fills it yet: it is the same
#: class of accumulating counter, and leaving a hole would silently reopen the
#: hole the moment a source starts populating it.
_SNAPSHOT_COLUMNS: tuple[str, ...] = (
    "likes",
    "dislikes",
    "reposts",
    "replies",
    "views",
    "author_followers",
    "is_holder_verified",
)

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

    ``NaN`` and ``±inf`` are rejected explicitly. Without the ``isfinite`` guard
    a ``NaN`` lookback slips past ``<= 0`` (every comparison with ``NaN`` is
    false) and fails later inside :class:`~datetime.timedelta` with a message
    that names neither the argument nor the caller.
    """
    close = ensure_utc(context_bar_close_utc)
    if not isinstance(lookback_hours, (int, float)) or isinstance(lookback_hours, bool):
        raise TypeError(
            f"lookback_hours must be a number, got {type(lookback_hours).__name__}."
        )
    if not math.isfinite(lookback_hours):
        raise ValueError(
            f"lookback_hours must be a finite number, got {lookback_hours!r}."
        )
    if lookback_hours <= 0:
        raise ValueError(f"lookback_hours must be positive, got {lookback_hours}.")
    return close - timedelta(hours=lookback_hours), close


def _require_symbol(symbol: str) -> str:
    if symbol not in ASSETS_BY_SYMBOL:
        raise ValueError(f"Unknown ticker {symbol!r}; not in the HengSeng universe.")
    return symbol


def _post_select(*, include_raw_payload: bool) -> tuple[tuple[str, ...], int]:
    """Post ``SELECT`` expressions plus how many masks need the close bound.

    Each snapshot column becomes ``CASE WHEN scraped_at <= ? THEN col ELSE NULL``
    so a row observed *after* the bar close never exposes the future counters.
    ``engagement_is_causal`` is emitted alongside so a downstream feature can
    distinguish "this post has no likes yet" from "this post's likes were
    observed later".
    """
    expressions: list[str] = []
    masks = 0
    for name in _POST_COLUMNS:
        if name == "raw_payload" and not include_raw_payload:
            continue
        if name in _SNAPSHOT_COLUMNS:
            expressions.append(
                f'CASE WHEN scraped_at <= ? THEN "{name}" ELSE NULL END AS "{name}"'
            )
            masks += 1
        else:
            expressions.append(f'"{name}"')
    expressions.append(
        "CASE WHEN scraped_at <= ? THEN true ELSE false END AS engagement_is_causal"
    )
    masks += 1
    return tuple(expressions), masks


def _fetch(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    select_expressions: Sequence[str],
    tiebreak: str,
    *,
    mask_count: int,
    symbol: str,
    context_bar_close_utc: datetime | str,
    lookback_hours: float,
) -> list[dict[str, Any]]:
    start, close = eligible_window(context_bar_close_utc, lookback_hours=lookback_hours)
    cursor = conn.execute(
        f'SELECT {", ".join(select_expressions)} FROM "{table}" '
        "WHERE symbol = ? AND published_at > ? AND published_at <= ? "
        f'ORDER BY published_at, "{tiebreak}"',
        # SELECT placeholders are bound before the WHERE clause ones.
        [close] * mask_count + [symbol, start, close],
    )
    names = [description[0] for description in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def fetch_eligible_posts(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    context_bar_close_utc: datetime | str,
    *,
    lookback_hours: float,
    include_raw_payload: bool = False,
) -> list[dict[str, Any]]:
    """Posts usable for predicting the bar after ``context_bar_close_utc``.

    Strictly ``published_at <= context_bar_close_utc`` and strictly
    ``published_at > close - lookback_hours``.

    Engagement and author-snapshot columns are NULL unless the row was already
    observed at or before the close; ``engagement_is_causal`` says which case a
    row is in. ``raw_payload`` is omitted unless ``include_raw_payload`` is set,
    because it carries actor ``ai_*`` annotations whose timing is not reviewed.
    """
    symbol = _require_symbol(symbol)
    expressions, masks = _post_select(include_raw_payload=include_raw_payload)
    return _fetch(
        conn,
        "raw_posts",
        expressions,
        "post_id",
        mask_count=masks,
        symbol=symbol,
        context_bar_close_utc=context_bar_close_utc,
        lookback_hours=lookback_hours,
    )


def _news_select(*, include_raw_payload: bool) -> tuple[tuple[str, ...], int]:
    """News ``SELECT`` expressions, masking ``exa_score`` by ``ingested_at``.

    ``exa_score`` is assigned by Exa at search/ingest time, not when the
    article was published, so it carries the same observation-time gate as
    ``raw_posts`` engagement snapshots.
    """
    expressions: list[str] = []
    masks = 0
    for name in _NEWS_COLUMNS:
        if name == "raw_payload" and not include_raw_payload:
            continue
        if name == "exa_score":
            expressions.append(
                'CASE WHEN ingested_at <= ? THEN "exa_score" ELSE NULL END AS "exa_score"'
            )
            masks += 1
        else:
            expressions.append(f'"{name}"')
    return tuple(expressions), masks


def fetch_eligible_news(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    context_bar_close_utc: datetime | str,
    *,
    lookback_hours: float,
    include_raw_payload: bool = False,
) -> list[dict[str, Any]]:
    """News articles usable for predicting the bar after ``context_bar_close_utc``.

    Same strict UTC gate as :func:`fetch_eligible_posts`. ``exa_score`` is
    masked to NULL unless ``ingested_at <= context_bar_close_utc``, and
    ``raw_payload`` is excluded unless ``include_raw_payload`` is set.
    """
    symbol = _require_symbol(symbol)
    expressions, masks = _news_select(include_raw_payload=include_raw_payload)
    return _fetch(
        conn,
        "news_articles",
        expressions,
        "article_id",
        mask_count=masks,
        symbol=symbol,
        context_bar_close_utc=context_bar_close_utc,
        lookback_hours=lookback_hours,
    )
