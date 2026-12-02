"""Storage write boundary: UTC enforcement, multi-ticker keys, and constraints."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pytest

from hengseng_agent.storage.db import init_db
from hengseng_agent.storage.schema import TABLE_NAMES
from hengseng_agent.storage.writers import insert_rows, upsert_rows

UTC = timezone.utc
T0 = datetime(2026, 12, 2, 5, 0, tzinfo=UTC)

TIMESTAMP_COLUMNS: dict[str, tuple[str, ...]] = {
    "ohlcv_bars": ("bar_start_utc", "bar_end_utc", "ingested_at"),
    "raw_posts": ("published_at", "scraped_at"),
    "news_articles": ("published_at", "ingested_at"),
    "extracted_signals": ("published_at", "extracted_at"),
    "failed_extractions": ("failed_at",),
    "support_resistance_levels": ("as_of_utc", "created_at"),
    "prediction_ledger": (
        "as_of_close_utc",
        "target_bar_open_utc",
        "target_bar_close_utc",
        "verified_at",
        "created_at",
    ),
}


def valid_row(table: str, **overrides: Any) -> dict[str, Any]:
    """Return a row that satisfies every NOT NULL and CHECK on ``table``."""
    rows: dict[str, dict[str, Any]] = {
        "ohlcv_bars": {
            "symbol": "0700.HK",
            "exchange": "HKEX",
            "interval_minutes": 5,
            "bar_start_utc": T0,
            "bar_end_utc": T0 + timedelta(minutes=5),
            "open": 400.0,
            "high": 401.0,
            "low": 399.0,
            "close": 400.5,
            "source": "yfinance",
            "ingested_at": T0 + timedelta(minutes=6),
        },
        "raw_posts": {
            "source": "naver",
            "post_id": "433204667",
            "exchange": "KRX",
            "symbol": "005930.KS",
            "title": "오늘 플러스 5%이상입니다.",
            "text": "갑니다 가요",
            "published_at": T0,
            "scraped_at": T0 + timedelta(minutes=1),
        },
        "news_articles": {
            "article_id": "news-1",
            "symbol": "0700.HK",
            "exchange": "HKEX",
            "title": "Tencent beats estimates",
            "url": "https://example.com/news-1",
            "published_at": T0,
            "ingested_at": T0 + timedelta(minutes=1),
        },
        "extracted_signals": {
            "signal_id": "signal-1",
            "source": "naver",
            "source_item_id": "433204667",
            "symbol": "005930.KS",
            "exchange": "KRX",
            "sentiment_score": 0.5,
            "direction": "bullish",
            "conviction": 0.6,
            "relevance_confidence": 0.9,
            "prompt_version": "v1",
            "published_at": T0,
            "extracted_at": T0 + timedelta(minutes=2),
        },
        "failed_extractions": {
            "failure_id": "failure-1",
            "source": "naver",
            "error_type": "validation_error",
            "error_message": "sentiment_score missing",
            "failed_at": T0,
        },
        "support_resistance_levels": {
            "level_id": "level-1",
            "symbol": "0700.HK",
            "exchange": "HKEX",
            "as_of_utc": T0,
            "level_price": 400.0,
            "level_type": "support",
            "method": "swing_low",
            "strength": 0.7,
            "touches": 3,
            "created_at": T0,
        },
        "prediction_ledger": {
            "prediction_id": "pred-1",
            "symbol": "0700.HK",
            "exchange": "HKEX",
            "model_stage": "next_bar",
            "model_version": "lgbm-v1",
            "as_of_close_utc": T0,
            "target_bar_open_utc": T0 + timedelta(hours=1),
            "target_bar_close_utc": T0 + timedelta(hours=1, minutes=5),
            "current_price": 400.0,
            "pred_log_return": 0.001,
            "pred_price_next": 400.4,
            "position_side": "long",
            "position_size": 0.25,
            "created_at": T0,
        },
    }
    row = dict(rows[table])
    row.update(overrides)
    return row


@pytest.fixture
def conn(tmp_path: Path):
    connection = init_db(tmp_path / "hengseng.duckdb")
    yield connection
    connection.close()


@pytest.mark.parametrize("table", TABLE_NAMES)
def test_naive_datetime_is_rejected_for_every_timestamp_column(
    conn: duckdb.DuckDBPyConnection, table: str
) -> None:
    for column in TIMESTAMP_COLUMNS[table]:
        naive = T0.replace(tzinfo=None)
        with pytest.raises(ValueError, match="Naive"):
            insert_rows(conn, table, [valid_row(table, **{column: naive})])  # type: ignore[arg-type]


@pytest.mark.parametrize("table", TABLE_NAMES)
def test_timezone_less_string_is_rejected_for_every_timestamp_column(
    conn: duckdb.DuckDBPyConnection, table: str
) -> None:
    for column in TIMESTAMP_COLUMNS[table]:
        with pytest.raises(ValueError, match="Naive"):
            insert_rows(
                conn,
                table,
                [valid_row(table, **{column: "2026-12-02T05:00:00"})],  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="Naive"):
            insert_rows(
                conn,
                table,
                [valid_row(table, **{column: "2026-12-02"})],  # type: ignore[arg-type]
            )
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_offset_timestamp_is_stored_as_utc(conn: duckdb.DuckDBPyConnection) -> None:
    insert_rows(
        conn,
        "raw_posts",
        [valid_row("raw_posts", published_at="2026-12-02T02:42:02+09:00")],
    )
    published = conn.execute("SELECT published_at FROM raw_posts").fetchone()[0]
    assert published == datetime(2026, 12, 1, 17, 42, 2, tzinfo=UTC)
    assert published.utcoffset() == timedelta(0)


def test_single_post_can_be_attributed_to_two_tickers(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    shared = {"source": "naver", "post_id": "433204667", "exchange": "KRX"}
    written = insert_rows(
        conn,
        "raw_posts",
        [
            valid_row("raw_posts", **shared, symbol="005930.KS"),
            valid_row("raw_posts", **shared, symbol="000660.KS"),
        ],
    )
    assert written == 2
    assert conn.execute(
        "SELECT symbol FROM raw_posts WHERE post_id = '433204667' ORDER BY symbol"
    ).fetchall() == [("000660.KS",), ("005930.KS",)]


def test_single_article_can_be_attributed_to_two_tickers(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    shared = {
        "article_id": "news-1",
        "exchange": "HKEX",
        "url": "https://example.com/news-1",
    }
    written = insert_rows(
        conn,
        "news_articles",
        [
            valid_row("news_articles", **shared, symbol="0700.HK"),
            valid_row("news_articles", **shared, symbol="9988.HK"),
        ],
    )
    assert written == 2
    assert conn.execute(
        "SELECT symbol FROM news_articles WHERE article_id = 'news-1' ORDER BY symbol"
    ).fetchall() == [("0700.HK",), ("9988.HK",)]


def test_duplicate_post_ticker_pair_is_rejected(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    row = valid_row("raw_posts")
    insert_rows(conn, "raw_posts", [row])
    with pytest.raises(duckdb.ConstraintException):
        insert_rows(conn, "raw_posts", [row])


def test_duplicate_extracted_signal_is_rejected(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    insert_rows(conn, "extracted_signals", [valid_row("extracted_signals")])

    duplicate = valid_row("extracted_signals", signal_id="signal-2")
    with pytest.raises(duckdb.ConstraintException):
        insert_rows(conn, "extracted_signals", [duplicate])


def test_extraction_for_new_prompt_version_is_allowed(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    insert_rows(conn, "extracted_signals", [valid_row("extracted_signals")])
    insert_rows(
        conn,
        "extracted_signals",
        [valid_row("extracted_signals", signal_id="signal-2", prompt_version="v2")],
    )
    assert conn.execute("SELECT count(*) FROM extracted_signals").fetchone()[0] == 2


INVALID_CONSTRAINT_ROWS: list[tuple[str, dict[str, Any], str]] = [
    (
        "ohlcv_bars",
        {"bar_end_utc": T0},
        "bar_end_utc_after_bar_start_utc",
    ),
    (
        "ohlcv_bars",
        {"bar_end_utc": T0 - timedelta(minutes=5)},
        "bar_end_utc_before_bar_start_utc",
    ),
    ("ohlcv_bars", {"interval_minutes": 0}, "interval_minutes_zero"),
    ("ohlcv_bars", {"interval_minutes": -5}, "interval_minutes_negative"),
    ("ohlcv_bars", {"open": 0.0}, "open_not_positive"),
    ("ohlcv_bars", {"close": -1.0}, "close_not_positive"),
    ("ohlcv_bars", {"high": 398.0}, "high_below_low"),
    ("extracted_signals", {"sentiment_score": 1.01}, "sentiment_score_above_range"),
    ("extracted_signals", {"sentiment_score": -1.01}, "sentiment_score_below_range"),
    ("extracted_signals", {"conviction": 1.01}, "conviction_above_range"),
    ("extracted_signals", {"conviction": -0.01}, "conviction_below_range"),
    (
        "extracted_signals",
        {"relevance_confidence": 1.01},
        "relevance_confidence_above_range",
    ),
    (
        "extracted_signals",
        {"relevance_confidence": -0.01},
        "relevance_confidence_below_range",
    ),
    ("extracted_signals", {"direction": "sideways"}, "invalid_direction"),
    (
        "prediction_ledger",
        {"target_bar_close_utc": T0 + timedelta(hours=1)},
        "target_bar_close_not_after_open",
    ),
    (
        "prediction_ledger",
        {"target_bar_open_utc": T0 - timedelta(seconds=1)},
        "target_bar_before_as_of",
    ),
    ("prediction_ledger", {"position_side": "sideways"}, "invalid_position_side"),
    (
        "prediction_ledger",
        {"pred_lower": 402.0, "pred_upper": 398.0},
        "pred_lower_above_pred_upper",
    ),
]


@pytest.mark.parametrize(
    ("table", "overrides", "reason"),
    INVALID_CONSTRAINT_ROWS,
    ids=[case[2] for case in INVALID_CONSTRAINT_ROWS],
)
def test_check_constraints_fail_loudly(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    overrides: dict[str, Any],
    reason: str,
) -> None:
    with pytest.raises(duckdb.ConstraintException):
        insert_rows(conn, table, [valid_row(table, **overrides)])  # type: ignore[arg-type]
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_boundary_values_inside_checks_are_accepted(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    for index, score in enumerate((-1.0, 1.0)):
        insert_rows(
            conn,
            "extracted_signals",
            [
                valid_row(
                    "extracted_signals",
                    signal_id=f"signal-score-{index}",
                    source_item_id=f"item-score-{index}",
                    sentiment_score=score,
                    conviction=0.0,
                    relevance_confidence=0.0,
                )
            ],
        )
    for index, direction in enumerate(("bullish", "bearish", "neutral")):
        insert_rows(
            conn,
            "extracted_signals",
            [
                valid_row(
                    "extracted_signals",
                    signal_id=f"signal-direction-{index}",
                    source_item_id=f"item-direction-{index}",
                    direction=direction,
                )
            ],
        )
    for index, side in enumerate(("long", "short", "flat")):
        insert_rows(
            conn,
            "prediction_ledger",
            [
                valid_row(
                    "prediction_ledger",
                    prediction_id=f"pred-side-{index}",
                    symbol=f"070{index}.HK",
                    target_bar_open_utc=T0 + timedelta(hours=index + 1),
                    target_bar_close_utc=T0 + timedelta(hours=index + 1, minutes=5),
                    position_side=side,
                )
            ],
        )
    assert conn.execute("SELECT count(*) FROM extracted_signals").fetchone()[0] == 5
    assert conn.execute("SELECT count(*) FROM prediction_ledger").fetchone()[0] == 3


def test_upsert_updates_bar_in_place(conn: duckdb.DuckDBPyConnection) -> None:
    bar = valid_row("ohlcv_bars")
    insert_rows(conn, "ohlcv_bars", [bar])
    upsert_rows(conn, "ohlcv_bars", [dict(bar, close=401.25)])

    rows = conn.execute("SELECT close FROM ohlcv_bars").fetchall()
    assert rows == [(401.25,)]


def test_prediction_ledger_unique_key_blocks_and_upserts(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    row = valid_row("prediction_ledger")
    insert_rows(conn, "prediction_ledger", [row])

    with pytest.raises(duckdb.ConstraintException):
        insert_rows(
            conn,
            "prediction_ledger",
            [dict(row, prediction_id="pred-2", current_price=999.0)],
        )

    upsert_rows(
        conn,
        "prediction_ledger",
        [dict(row, prediction_id="pred-2", current_price=999.0)],
        conflict_columns=(
            "symbol",
            "target_bar_open_utc",
            "model_stage",
            "model_version",
        ),
    )
    assert conn.execute(
        "SELECT prediction_id, current_price FROM prediction_ledger"
    ).fetchall() == [("pred-2", 999.0)]


def test_json_payload_round_trips(conn: duckdb.DuckDBPyConnection) -> None:
    payload = {"nested": {"k": "값"}, "count": 3}
    insert_rows(conn, "raw_posts", [valid_row("raw_posts", raw_payload=payload)])

    stored = conn.execute("SELECT raw_payload FROM raw_posts").fetchone()[0]
    assert json.loads(stored) == payload
    assert "값" in stored


def test_writer_rejects_unknown_columns(conn: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(ValueError, match="no column"):
        insert_rows(conn, "raw_posts", [valid_row("raw_posts", ticker="005930.KS")])


def test_writer_rejects_missing_required_columns(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    row = valid_row("raw_posts")
    del row["published_at"]
    with pytest.raises(ValueError, match="required"):
        insert_rows(conn, "raw_posts", [row])


def test_writer_rejects_none_in_not_null_column(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    with pytest.raises(ValueError, match="NOT NULL"):
        insert_rows(conn, "raw_posts", [valid_row("raw_posts", symbol=None)])


def test_writer_rejects_unknown_table(conn: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(ValueError, match="Unknown table"):
        insert_rows(conn, "not_a_table", [{}])  # type: ignore[arg-type]


def test_writer_without_rows_is_a_noop(conn: duckdb.DuckDBPyConnection) -> None:
    assert insert_rows(conn, "raw_posts", []) == 0
    assert upsert_rows(conn, "raw_posts", []) == 0


# --- Mixed-shape batches -----------------------------------------------------
# Rows are validated individually: a nullable column present in one row of a
# batch must not raise KeyError for the rows that omit it, and a required
# column missing from any row must raise a descriptive ValueError.


@pytest.mark.parametrize("order", ["optional_first", "optional_second"])
def test_mixed_shape_batch_null_fills_missing_optional_columns(
    conn: duckdb.DuckDBPyConnection, order: str
) -> None:
    second_start = T0 + timedelta(minutes=5)
    with_volume = valid_row("ohlcv_bars", volume=1_000)
    without_volume = valid_row(
        "ohlcv_bars",
        bar_start_utc=second_start,
        bar_end_utc=second_start + timedelta(minutes=5),
        ingested_at=second_start + timedelta(minutes=6),
        close=401.0,
    )
    rows = (
        [with_volume, without_volume]
        if order == "optional_first"
        else [without_volume, with_volume]
    )

    assert insert_rows(conn, "ohlcv_bars", rows) == 2
    assert conn.execute(
        "SELECT bar_start_utc, volume FROM ohlcv_bars ORDER BY bar_start_utc"
    ).fetchall() == [(T0, 1000), (second_start, None)]


def test_mixed_shape_batch_missing_required_column_raises_value_error(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    complete = valid_row("raw_posts")
    incomplete = valid_row("raw_posts", post_id="433204668")
    del incomplete["scraped_at"]

    # KeyError is not a ValueError, so this fails loudly if the writer regresses
    # to row[name] lookups: a missing NOT NULL column in row 2 must be reported
    # per row, not surface as a bare KeyError.
    with pytest.raises(ValueError, match="missing required") as excinfo:
        insert_rows(conn, "raw_posts", [complete, incomplete])
    assert "scraped_at" in str(excinfo.value)
    assert "row 1" in str(excinfo.value)
    assert conn.execute("SELECT count(*) FROM raw_posts").fetchone()[0] == 0


def test_explicit_none_in_optional_column_matches_omitted_value(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    first = valid_row("ohlcv_bars", volume=None)
    second_start = T0 + timedelta(minutes=5)
    second = valid_row(
        "ohlcv_bars",
        bar_start_utc=second_start,
        bar_end_utc=second_start + timedelta(minutes=5),
        ingested_at=second_start + timedelta(minutes=6),
    )
    assert insert_rows(conn, "ohlcv_bars", [first, second]) == 2
    assert conn.execute("SELECT volume FROM ohlcv_bars").fetchall() == [
        (None,),
        (None,),
    ]


# --- Non-finite numbers ------------------------------------------------------
# DuckDB stores NaN/inf in DOUBLE columns and its CHECKs do not reject them
# (NaN > 0 evaluates to True), so the writer must refuse them.

NON_FINITE_VALUES = [
    (float("nan"), "nan"),
    (float("inf"), "pos_inf"),
    (float("-inf"), "neg_inf"),
]


@pytest.mark.parametrize(
    ("value", "reason"), NON_FINITE_VALUES, ids=[case[1] for case in NON_FINITE_VALUES]
)
@pytest.mark.parametrize("column", ["open", "close"])
def test_non_finite_ohlcv_prices_are_rejected(
    conn: duckdb.DuckDBPyConnection, column: str, value: float, reason: str
) -> None:
    with pytest.raises(ValueError, match="finite"):
        insert_rows(conn, "ohlcv_bars", [valid_row("ohlcv_bars", **{column: value})])
    assert conn.execute("SELECT count(*) FROM ohlcv_bars").fetchone()[0] == 0


@pytest.mark.parametrize(
    ("value", "reason"), NON_FINITE_VALUES, ids=[case[1] for case in NON_FINITE_VALUES]
)
@pytest.mark.parametrize("column", ["pred_log_return", "pred_price_next"])
def test_non_finite_predictions_are_rejected(
    conn: duckdb.DuckDBPyConnection, column: str, value: float, reason: str
) -> None:
    with pytest.raises(ValueError, match="finite"):
        insert_rows(
            conn, "prediction_ledger", [valid_row("prediction_ledger", **{column: value})]
        )
    assert conn.execute("SELECT count(*) FROM prediction_ledger").fetchone()[0] == 0


@pytest.mark.parametrize(
    ("value", "reason"), NON_FINITE_VALUES, ids=[case[1] for case in NON_FINITE_VALUES]
)
def test_non_finite_signal_scores_are_rejected(
    conn: duckdb.DuckDBPyConnection, value: float, reason: str
) -> None:
    with pytest.raises(ValueError, match="finite"):
        insert_rows(
            conn,
            "extracted_signals",
            [valid_row("extracted_signals", sentiment_score=value)],
        )
    assert conn.execute("SELECT count(*) FROM extracted_signals").fetchone()[0] == 0


# --- Strict numeric typing ---------------------------------------------------
# DuckDB would otherwise coerce True -> 1, 5.7 -> 6, and "400.5" -> 400.5.

INVALID_NUMERIC_TYPES = [
    ("ohlcv_bars", {"interval_minutes": True}, "bool_into_integer"),
    ("ohlcv_bars", {"interval_minutes": 5.7}, "float_into_integer"),
    ("ohlcv_bars", {"open": True}, "bool_into_double"),
    ("ohlcv_bars", {"open": "400.5"}, "str_into_double"),
    ("ohlcv_bars", {"source": True}, "bool_into_varchar"),
    ("support_resistance_levels", {"touches": 3.0}, "float_into_bigint"),
    ("support_resistance_levels", {"touches": False}, "bool_into_bigint"),
    ("prediction_ledger", {"position_size": "0.25"}, "str_into_double"),
]


@pytest.mark.parametrize(
    ("table", "overrides", "reason"),
    INVALID_NUMERIC_TYPES,
    ids=[case[2] for case in INVALID_NUMERIC_TYPES],
)
def test_non_numeric_types_are_rejected(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    overrides: dict[str, Any],
    reason: str,
) -> None:
    with pytest.raises(TypeError):
        insert_rows(conn, table, [valid_row(table, **overrides)])  # type: ignore[arg-type]
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_boolean_values_are_accepted_in_boolean_columns(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    insert_rows(conn, "raw_posts", [valid_row("raw_posts", is_holder_verified=True)])
    assert conn.execute("SELECT is_holder_verified FROM raw_posts").fetchone()[0] is True


def test_numpy_scalars_are_accepted_in_numeric_columns(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    """Pandas/yfinance hand back numpy scalars; they are exact numbers."""
    insert_rows(
        conn,
        "ohlcv_bars",
        [
            valid_row(
                "ohlcv_bars",
                interval_minutes=np.int64(5),
                open=np.float64(400.0),
                high=np.float32(401.0),
                volume=np.int64(1_000),
            )
        ],
    )
    assert conn.execute(
        "SELECT interval_minutes, open, volume FROM ohlcv_bars"
    ).fetchall() == [(5, 400.0, 1000)]


# --- Duplicate conflict keys inside one upsert batch -------------------------


def test_upsert_rejects_duplicate_primary_keys_in_one_batch(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    first = valid_row("ohlcv_bars")
    second = valid_row("ohlcv_bars", close=402.0)

    with pytest.raises(ValueError, match="duplicate conflict key"):
        upsert_rows(conn, "ohlcv_bars", [first, second])
    assert conn.execute("SELECT count(*) FROM ohlcv_bars").fetchone()[0] == 0


def test_upsert_rejects_equivalent_utc_timestamps_as_one_conflict_key(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    natural_key = (
        "symbol",
        "target_bar_open_utc",
        "model_stage",
        "model_version",
    )
    first = valid_row(
        "prediction_ledger",
        target_bar_open_utc="2026-12-02T06:00:00Z",
        target_bar_close_utc="2026-12-02T06:05:00Z",
    )
    # 15:00+09:00 is the same instant as 06:00Z, so normalization must catch it.
    second = valid_row(
        "prediction_ledger",
        prediction_id="pred-2",
        target_bar_open_utc="2026-12-02T15:00:00+09:00",
        target_bar_close_utc="2026-12-02T15:05:00+09:00",
    )

    with pytest.raises(ValueError, match="duplicate conflict key"):
        upsert_rows(
            conn,
            "prediction_ledger",
            [first, second],
            conflict_columns=natural_key,
        )
    assert conn.execute("SELECT count(*) FROM prediction_ledger").fetchone()[0] == 0


def test_upsert_accepts_distinct_conflict_keys_in_one_batch(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    second_start = T0 + timedelta(minutes=5)
    rows = [
        valid_row("ohlcv_bars"),
        valid_row(
            "ohlcv_bars",
            bar_start_utc=second_start,
            bar_end_utc=second_start + timedelta(minutes=5),
            ingested_at=second_start + timedelta(minutes=6),
            close=401.0,
        ),
    ]
    assert upsert_rows(conn, "ohlcv_bars", rows) == 2


def test_upsert_rejects_string_conflict_columns(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    with pytest.raises(TypeError, match="sequence of column names"):
        upsert_rows(
            conn,
            "ohlcv_bars",
            [valid_row("ohlcv_bars")],
            conflict_columns="symbol",  # type: ignore[arg-type]
        )
    assert conn.execute("SELECT count(*) FROM ohlcv_bars").fetchone()[0] == 0


# --- JSON payload validation -------------------------------------------------

INVALID_JSON_PAYLOADS = [
    ({"ratio": float("nan")}, ValueError, "nan_float_in_mapping"),
    ({"ratio": float("inf")}, ValueError, "inf_float_in_mapping"),
    ({"ratio": [1.0, float("-inf")]}, ValueError, "nested_neg_inf"),
    (float("nan"), ValueError, "bare_nan"),
    ('{"ratio": NaN}', ValueError, "nan_literal_in_string"),
    ('{"ratio": Infinity}', ValueError, "infinity_literal_in_string"),
    ("not json", ValueError, "malformed_json_string"),
    ({"when": datetime(2026, 12, 2, tzinfo=UTC)}, TypeError, "datetime_in_mapping"),
    ({"payload": object()}, TypeError, "object_in_mapping"),
]


@pytest.mark.parametrize(
    ("payload", "error", "reason"),
    INVALID_JSON_PAYLOADS,
    ids=[case[2] for case in INVALID_JSON_PAYLOADS],
)
def test_invalid_json_payload_is_rejected(
    conn: duckdb.DuckDBPyConnection,
    payload: Any,
    error: type[Exception],
    reason: str,
) -> None:
    with pytest.raises(error):
        insert_rows(conn, "raw_posts", [valid_row("raw_posts", raw_payload=payload)])
    assert conn.execute("SELECT count(*) FROM raw_posts").fetchone()[0] == 0


def test_valid_json_string_payload_round_trips(conn: duckdb.DuckDBPyConnection) -> None:
    insert_rows(
        conn, "raw_posts", [valid_row("raw_posts", raw_payload='{"a": 1.5, "값": "한글"}')]
    )
    stored = conn.execute("SELECT raw_payload FROM raw_posts").fetchone()[0]
    assert json.loads(stored) == {"a": 1.5, "값": "한글"}


# --- Schema CHECK coverage ---------------------------------------------------


def test_duplicate_article_ticker_pair_is_rejected(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    row = valid_row("news_articles")
    insert_rows(conn, "news_articles", [row])

    with pytest.raises(duckdb.ConstraintException):
        insert_rows(
            conn,
            "news_articles",
            [dict(row, url="https://example.com/news-1-dup")],
        )


def test_prediction_bounds_allow_equal_and_missing_limits(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    insert_rows(
        conn,
        "prediction_ledger",
        [valid_row("prediction_ledger", pred_lower=400.0, pred_upper=400.0)],
    )
    second_start = T0 + timedelta(hours=2)
    insert_rows(
        conn,
        "prediction_ledger",
        [
            valid_row(
                "prediction_ledger",
                prediction_id="pred-2",
                symbol="9988.HK",
                target_bar_open_utc=second_start,
                target_bar_close_utc=second_start + timedelta(minutes=5),
                pred_lower=398.0,
            )
        ],
    )
    assert conn.execute("SELECT count(*) FROM prediction_ledger").fetchone()[0] == 2


def test_mixed_shape_upsert_is_rejected_without_clobbering_existing_values(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    bar0 = valid_row("ohlcv_bars", volume=1000)
    insert_rows(conn, "ohlcv_bars", [bar0])

    second_start = T0 + timedelta(minutes=5)
    bar0_update_without_volume = valid_row("ohlcv_bars", close=401.0)
    bar1_with_volume = valid_row(
        "ohlcv_bars",
        bar_start_utc=second_start,
        bar_end_utc=second_start + timedelta(minutes=5),
        ingested_at=second_start + timedelta(minutes=6),
        volume=2500,
    )

    with pytest.raises(ValueError, match="uniform columns"):
        upsert_rows(conn, "ohlcv_bars", [bar0_update_without_volume, bar1_with_volume])

    assert conn.execute("SELECT close, volume FROM ohlcv_bars").fetchall() == [
        (400.5, 1000)
    ]


def test_upsert_rejects_empty_conflict_columns(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    with pytest.raises(ValueError, match="conflict_columns cannot be empty"):
        upsert_rows(
            conn,
            "ohlcv_bars",
            [valid_row("ohlcv_bars")],
            conflict_columns=(),
        )


def test_huge_int_overflow_into_double_raises_value_error(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    with pytest.raises(ValueError, match="representable float range"):
        insert_rows(conn, "ohlcv_bars", [valid_row("ohlcv_bars", close=10**400)])
