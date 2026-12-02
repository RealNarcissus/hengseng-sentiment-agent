"""Typed write boundary for the DuckDB storage layer.

Every value written into a ``TIMESTAMPTZ`` column is normalized through
:func:`hengseng_agent.time_utils.ensure_utc`. A naive datetime or a
timezone-less string therefore raises ``ValueError`` before it reaches DuckDB,
which would otherwise silently assume UTC and corrupt the zero-lookahead
alignment between social posts and market bars.

Column metadata (required columns, timestamp/JSON columns, the primary key) is
read from the live connection, so this module cannot drift from
:mod:`hengseng_agent.storage.schema`.

Values are also validated against the column kind before they reach DuckDB,
because DuckDB itself is permissive in ways that would corrupt a dataset: it
stores ``NaN``/``inf`` in ``DOUBLE`` columns, coerces ``"400.5"`` into a number,
rounds ``5.7`` into an ``INTEGER``, and accepts booleans everywhere. Every one
of those conversions is a silent data-quality bug, so they raise here instead.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, NotRequired, TypedDict

import duckdb

from ..time_utils import ensure_utc
from .schema import TABLE_NAMES

TableName = Literal[
    "ohlcv_bars",
    "raw_posts",
    "news_articles",
    "extracted_signals",
    "failed_extractions",
    "support_resistance_levels",
    "prediction_ledger",
]

JsonPayload = Mapping[str, Any] | Sequence[Any] | str


class OhlcvBarRow(TypedDict):
    symbol: str
    exchange: str
    interval_minutes: int
    bar_start_utc: datetime | str
    bar_end_utc: datetime | str
    open: float
    high: float
    low: float
    close: float
    source: str
    ingested_at: datetime | str
    adjusted_close: NotRequired[float | None]
    volume: NotRequired[int | None]


class RawPostRow(TypedDict):
    source: str
    post_id: str
    exchange: str
    symbol: str
    published_at: datetime | str
    scraped_at: datetime | str
    title: NotRequired[str | None]
    text: NotRequired[str | None]
    author: NotRequired[str | None]
    author_id: NotRequired[str | None]
    author_followers: NotRequired[int | None]
    url: NotRequired[str | None]
    likes: NotRequired[int | None]
    dislikes: NotRequired[int | None]
    reposts: NotRequired[int | None]
    replies: NotRequired[int | None]
    views: NotRequired[int | None]
    is_holder_verified: NotRequired[bool | None]
    language: NotRequired[str | None]
    raw_payload: NotRequired[JsonPayload | None]


class NewsArticleRow(TypedDict):
    article_id: str
    symbol: str
    exchange: str
    url: str
    published_at: datetime | str
    ingested_at: datetime | str
    title: NotRequired[str | None]
    source_name: NotRequired[str | None]
    author: NotRequired[str | None]
    summary: NotRequired[str | None]
    text: NotRequired[str | None]
    exa_score: NotRequired[float | None]
    search_query: NotRequired[str | None]
    raw_payload: NotRequired[JsonPayload | None]


class ExtractedSignalRow(TypedDict):
    signal_id: str
    source: str
    source_item_id: str
    symbol: str
    exchange: str
    sentiment_score: float
    direction: Literal["bullish", "bearish", "neutral"]
    conviction: float
    relevance_confidence: float
    prompt_version: str
    published_at: datetime | str
    extracted_at: datetime | str
    crowd_price_level: NotRequired[float | None]
    is_sarcastic: NotRequired[bool | None]
    catalyst_type: NotRequired[str | None]
    evidence: NotRequired[str | None]
    model: NotRequired[str | None]
    prompt_tokens: NotRequired[int | None]
    completion_tokens: NotRequired[int | None]


class FailedExtractionRow(TypedDict):
    failure_id: str
    source: str
    error_type: str
    error_message: str
    failed_at: datetime | str
    source_item_id: NotRequired[str | None]
    symbol: NotRequired[str | None]
    exchange: NotRequired[str | None]
    finish_reason: NotRequired[str | None]
    raw_response: NotRequired[str | None]


class SupportResistanceLevelRow(TypedDict):
    level_id: str
    symbol: str
    exchange: str
    as_of_utc: datetime | str
    level_price: float
    level_type: str
    method: str
    strength: float
    touches: int
    created_at: datetime | str


class PredictionLedgerRow(TypedDict):
    prediction_id: str
    symbol: str
    exchange: str
    model_stage: str
    model_version: str
    as_of_close_utc: datetime | str
    target_bar_open_utc: datetime | str
    target_bar_close_utc: datetime | str
    current_price: float
    pred_log_return: float
    pred_price_next: float
    position_side: Literal["long", "short", "flat"]
    position_size: float
    created_at: datetime | str
    pred_lower: NotRequired[float | None]
    pred_upper: NotRequired[float | None]
    actual_price_next: NotRequired[float | None]
    actual_log_return: NotRequired[float | None]
    verified_at: NotRequired[datetime | str | None]


@dataclass(frozen=True)
class _Column:
    name: str
    data_type: str
    is_timestamptz: bool
    is_json: bool
    is_double: bool
    is_int: bool
    is_boolean: bool
    nullable: bool


_DOUBLE_TYPE = "DOUBLE"
_INTEGER_TYPES = ("INTEGER", "BIGINT")


def _columns(conn: duckdb.DuckDBPyConnection, table: TableName) -> tuple[_Column, ...]:
    rows = conn.execute(
        "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
        "WHERE table_schema = 'main' AND table_name = ? ORDER BY ordinal_position",
        [table],
    ).fetchall()
    if not rows:
        raise ValueError(f"Table {table!r} does not exist; call init_db() first.")
    columns: list[_Column] = []
    for name, data_type, is_nullable in rows:
        upper = data_type.upper()
        columns.append(
            _Column(
                name=name,
                data_type=upper,
                is_timestamptz="TIMESTAMP WITH TIME ZONE" in upper,
                is_json=upper == "JSON",
                is_double=upper == _DOUBLE_TYPE,
                is_int=upper in _INTEGER_TYPES,
                is_boolean=upper == "BOOLEAN",
                nullable=is_nullable.upper() == "YES",
            )
        )
    return tuple(columns)


def _primary_key(conn: duckdb.DuckDBPyConnection, table: TableName) -> tuple[str, ...]:
    row = conn.execute(
        "SELECT constraint_column_names FROM duckdb_constraints() "
        "WHERE schema_name = 'main' AND table_name = ? AND constraint_type = 'PRIMARY KEY'",
        [table],
    ).fetchone()
    if row is None:
        raise ValueError(f"Table {table!r} has no primary key to upsert on.")
    return tuple(row[0])


def _reject_json_constant(token: str) -> Any:
    """``json.loads`` hook: ``NaN``/``Infinity`` are not valid JSON."""
    raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def _coerce_json(table: TableName, column: _Column, value: Any) -> str:
    if isinstance(value, str):
        try:
            json.loads(value, parse_constant=_reject_json_constant)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{table}.{column.name}: {value!r} is not valid JSON ({exc})."
            ) from exc
        return value
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise type(exc)(
            f"{table}.{column.name}: cannot serialize payload as JSON ({exc})."
        ) from exc


def _coerce(table: TableName, column: _Column, value: Any) -> Any:
    if value is None:
        if not column.nullable:
            raise ValueError(
                f"{table}.{column.name} is NOT NULL and cannot be None."
            )
        return None
    if isinstance(value, bool) and not column.is_boolean:
        raise TypeError(
            f"{table}.{column.name} is {column.data_type} and does not accept a "
            "boolean; use an explicit number/string (booleans are only valid in "
            "BOOLEAN columns)."
        )
    if column.is_timestamptz:
        try:
            return ensure_utc(value)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"{table}.{column.name}: {exc}") from exc
    if column.is_json:
        return _coerce_json(table, column, value)
    if column.is_double:
        # DuckDB would happily coerce "400.5" or True; require a real number.
        if not isinstance(value, numbers.Real):
            raise TypeError(
                f"{table}.{column.name} is DOUBLE and requires a number, got "
                f"{type(value).__name__}."
            )
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(
                f"{table}.{column.name} is outside the representable float range."
            ) from exc
        if not math.isfinite(number):
            raise ValueError(
                f"{table}.{column.name} must be a finite number, got {number!r}."
            )
        return number
    if column.is_int:
        # DuckDB would silently round 5.7 to 6 and coerce True to 1.
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(
                f"{table}.{column.name} is {column.data_type} and requires an "
                f"integer, got {type(value).__name__}."
            )
        return int(value)
    return value


def _prepare_rows(
    table: TableName,
    columns: tuple[_Column, ...],
    rows: Sequence[Mapping[str, Any]],
    *,
    require_uniform_keys: bool = False,
) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    by_name = {column.name: column for column in columns}
    provided: dict[str, None] = {}
    first_keys: frozenset[str] | None = None
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(
                f"{table} rows must be mappings, got {type(row).__name__}."
            )
        unknown = row.keys() - by_name.keys()
        if unknown:
            raise ValueError(
                f"{table} has no column(s) {sorted(unknown)}; "
                f"known columns: {sorted(by_name)}."
            )
        missing = [
            column.name
            for column in columns
            if not column.nullable and column.name not in row
        ]
        if missing:
            raise ValueError(
                f"{table} row {index} is missing required column(s) "
                f"{missing}; NOT NULL columns must be present in every row."
            )
        row_keys = frozenset(row.keys())
        if require_uniform_keys:
            if first_keys is None:
                first_keys = row_keys
            elif row_keys != first_keys:
                diff = sorted(first_keys ^ row_keys)
                raise ValueError(
                    f"{table} upsert batch must have uniform columns across all rows; "
                    f"row {index} differs in {diff}."
                )
        provided.update(dict.fromkeys(row))

    names = tuple(name for name in by_name if name in provided)
    prepared = [
        {
            # A nullable column may be present in only some rows of an insert
            # batch; the other rows write NULL rather than failing with KeyError.
            name: _coerce(table, by_name[name], row.get(name))
            for name in names
        }
        for row in rows
    ]
    return names, prepared


def _reject_duplicate_conflict_keys(
    table: TableName,
    conflict: tuple[str, ...],
    prepared: Sequence[Mapping[str, Any]],
) -> None:
    """Fail loudly when one batch targets the same conflict key twice.

    DuckDB's ``ON CONFLICT`` accepts duplicate keys inside a single statement
    and keeps just one row, which silently loses data while returning the full
    inserted-row count.
    """
    seen: dict[tuple[Any, ...], int] = {}
    for index, row in enumerate(prepared):
        key = tuple(row[name] for name in conflict)
        if key in seen:
            rendered = ", ".join(
                f"{name}={value!r}" for name, value in zip(conflict, key)
            )
            raise ValueError(
                f"{table} upsert batch has a duplicate conflict key "
                f"({rendered}) at rows {seen[key]} and {index}; ON CONFLICT "
                "would silently drop one row. Deduplicate the batch first."
            )
        seen[key] = index


def _write(
    conn: duckdb.DuckDBPyConnection,
    table: TableName,
    rows: Sequence[Mapping[str, Any]],
    *,
    upsert: bool,
    conflict_columns: Sequence[str] | None,
) -> int:
    if table not in TABLE_NAMES:
        raise ValueError(
            f"Unknown table {table!r}; expected one of {sorted(TABLE_NAMES)}."
        )
    if upsert and isinstance(conflict_columns, (str, bytes)):
        raise TypeError(
            f"{table} conflict_columns must be a sequence of column names, got "
            f"{type(conflict_columns).__name__} {conflict_columns!r}; pass "
            '("symbol",) rather than "symbol".'
        )
    if not rows:
        return 0

    columns = _columns(conn, table)
    names, prepared = _prepare_rows(
        table, columns, rows, require_uniform_keys=upsert
    )
    column_sql = ", ".join(f'"{name}"' for name in names)
    row_placeholder = "(" + ", ".join("?" for _ in names) + ")"
    placeholders = ", ".join(row_placeholder for _ in prepared)
    sql = f'INSERT INTO "{table}" ({column_sql}) VALUES {placeholders}'

    if upsert:
        if conflict_columns is None:
            conflict = _primary_key(conn, table)
        else:
            conflict = tuple(conflict_columns)
            if not conflict:
                raise ValueError(f"{table} conflict_columns cannot be empty.")
        unknown = set(conflict) - set(names)
        if unknown:
            raise ValueError(
                f"{table} upsert conflict column(s) {sorted(unknown)} are not "
                "present in the written rows."
            )
        _reject_duplicate_conflict_keys(table, conflict, prepared)
        conflict_sql = ", ".join(f'"{name}"' for name in conflict)
        updates = [name for name in names if name not in conflict]
        if updates:
            assignments = ", ".join(
                f'"{name}" = EXCLUDED."{name}"' for name in updates
            )
            sql += f" ON CONFLICT ({conflict_sql}) DO UPDATE SET {assignments}"
        else:
            sql += f" ON CONFLICT ({conflict_sql}) DO NOTHING"

    params = [row[name] for row in prepared for name in names]
    conn.execute(sql, params)
    return len(rows)


def insert_rows(
    conn: duckdb.DuckDBPyConnection,
    table: TableName,
    rows: Sequence[Mapping[str, Any]],
) -> int:
    """Insert ``rows`` into ``table``; duplicate keys raise ``ConstraintException``."""
    return _write(conn, table, rows, upsert=False, conflict_columns=None)


def upsert_rows(
    conn: duckdb.DuckDBPyConnection,
    table: TableName,
    rows: Sequence[Mapping[str, Any]],
    *,
    conflict_columns: Sequence[str] | None = None,
) -> int:
    """Insert ``rows``, updating the existing row on a key collision.

    ``conflict_columns`` defaults to the table's primary key. Pass the natural
    identity explicitly when it lives in a ``UNIQUE`` constraint instead, such
    as ``("symbol", "target_bar_open_utc", "model_stage", "model_version")`` for
    :data:`prediction_ledger`.
    """
    return _write(
        conn,
        table,
        rows,
        upsert=True,
        conflict_columns=conflict_columns,
    )
