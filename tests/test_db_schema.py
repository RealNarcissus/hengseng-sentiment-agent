"""DuckDB schema and TIMESTAMPTZ round-trip behavior."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pytest

from hengseng_agent.storage import db as db_module
from hengseng_agent.storage.db import connect_db, init_db
from hengseng_agent.storage.schema import TABLE_NAMES

UTC = timezone.utc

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


@pytest.fixture
def conn(tmp_path: Path):
    connection = init_db(tmp_path / "hengseng.duckdb")
    yield connection
    connection.close()


def test_init_db_creates_all_seven_tables(conn: duckdb.DuckDBPyConnection) -> None:
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main'"
        ).fetchall()
    }
    assert tables == set(TABLE_NAMES)
    assert len(TABLE_NAMES) == 7


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "twice.duckdb"
    first = init_db(path)
    first.close()
    second = init_db(path)
    assert second.execute("SELECT count(*) FROM duckdb_tables()").fetchone()[0] == 7
    second.close()


def test_timestamp_columns_are_timestamptz(conn: duckdb.DuckDBPyConnection) -> None:
    for table, columns in TIMESTAMP_COLUMNS.items():
        rows = conn.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = ?",
            [table],
        ).fetchall()
        types = {name: data_type for name, data_type in rows}
        for column in columns:
            assert column in types, f"{table}.{column} is missing"
            assert "WITH TIME ZONE" in types[column].upper(), (
                f"{table}.{column} must be TIMESTAMPTZ, got {types[column]}"
            )


def test_key_domain_columns_exist(conn: duckdb.DuckDBPyConnection) -> None:
    def columns(table: str) -> set[str]:
        return {
            row[0]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = ?",
                [table],
            ).fetchall()
        }

    raw_columns = columns("raw_posts")
    assert {
        "is_holder_verified",
        "likes",
        "dislikes",
        "reposts",
        "replies",
        "views",
        "author_followers",
    } <= raw_columns

    signal_columns = columns("extracted_signals")
    assert {
        "crowd_price_level",
        "is_sarcastic",
        "catalyst_type",
        "sentiment_score",
        "direction",
        "conviction",
        "relevance_confidence",
        "prompt_version",
        "prompt_tokens",
        "completion_tokens",
    } <= signal_columns

    assert {"finish_reason", "error_type", "error_message", "raw_response"} <= columns(
        "failed_extractions"
    )
    assert {"exa_score", "published_at", "ingested_at"} <= columns("news_articles")
    assert {
        "model_stage",
        "model_version",
        "position_side",
        "target_bar_open_utc",
    } <= columns("prediction_ledger")
    assert {"level_price", "level_type", "method", "strength", "touches"} <= columns(
        "support_resistance_levels"
    )


def test_utc_timestamp_store_and_retrieve(conn: duckdb.DuckDBPyConnection) -> None:
    # 2026-12-02 02:42:02 KST == 2026-12-01 17:42:02 UTC
    published = datetime(2026, 12, 2, 2, 42, 2, tzinfo=timezone(timedelta(hours=9)))
    scraped = datetime(2026, 12, 1, 17, 51, 31, tzinfo=UTC)

    conn.execute(
        """
        INSERT INTO raw_posts (
            source, post_id, exchange, symbol, title, text, author, author_id,
            author_followers, url, published_at, scraped_at, likes, dislikes,
            reposts, replies, views, is_holder_verified
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            "naver",
            "433204667",
            "KRX",
            "005930.KS",
            "오늘 플러스 5%이상입니다.",
            "갑니다 가요",
            "깃털",
            "29360965215496177",
            0,
            "https://m.stock.naver.com/domestic/stock/005930/discussion/433204667",
            published,
            scraped,
            3,
            2,
            0,
            0,
            21,
            False,
        ],
    )

    stored_published, stored_scraped, holder = conn.execute(
        "SELECT published_at, scraped_at, is_holder_verified FROM raw_posts"
    ).fetchone()

    assert stored_published == datetime(2026, 12, 1, 17, 42, 2, tzinfo=UTC)
    assert stored_published == published
    assert stored_scraped == scraped
    assert stored_published.utcoffset() == timedelta(0)
    assert stored_scraped.utcoffset() == timedelta(0)
    assert holder is False


def test_prediction_ledger_columns_roundtrip(conn: duckdb.DuckDBPyConnection) -> None:
    as_of = datetime(2026, 12, 2, 8, 0, tzinfo=UTC)
    target_open = datetime(2026, 12, 3, 1, 30, tzinfo=UTC)
    target_close = datetime(2026, 12, 3, 1, 35, tzinfo=UTC)
    now = datetime(2026, 12, 2, 8, 1, tzinfo=UTC)

    conn.execute(
        """
        INSERT INTO prediction_ledger (
            prediction_id, symbol, exchange, model_stage, model_version,
            as_of_close_utc, target_bar_open_utc, target_bar_close_utc,
            current_price, pred_log_return, pred_price_next, pred_lower,
            pred_upper, position_side, position_size, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            "pred-1",
            "0700.HK",
            "HKEX",
            "next_bar",
            "lgbm-v1",
            as_of,
            target_open,
            target_close,
            400.0,
            0.001,
            400.4,
            398.0,
            402.0,
            "long",
            0.25,
            now,
        ],
    )

    row = conn.execute(
        "SELECT as_of_close_utc, pred_log_return, position_side, verified_at "
        "FROM prediction_ledger WHERE prediction_id = 'pred-1'"
    ).fetchone()

    assert row[0] == as_of
    assert row[1] == pytest.approx(0.001)
    assert row[2] == "long"
    assert row[3] is None


def test_connect_db_creates_parent_directories_and_pins_utc(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "deep" / "hengseng.duckdb"
    conn = connect_db(db_path)
    try:
        assert db_path.exists()
        assert conn.execute("SELECT current_setting('TimeZone')").fetchone()[0] == "UTC"
    finally:
        conn.close()


def test_connect_db_renders_utc_offsets_under_seoul_tz(tmp_path: Path) -> None:
    db_path = tmp_path / "tz.duckdb"
    script = textwrap.dedent(
        f"""
        import os
        import time

        os.environ["TZ"] = "Asia/Seoul"
        time.tzset()

        import duckdb
        from datetime import datetime, timezone

        from hengseng_agent.storage.db import connect_db

        moment = datetime(2026, 12, 1, 17, 42, 2, tzinfo=timezone.utc)

        local = duckdb.connect()
        local.execute("CREATE TABLE t (ts TIMESTAMPTZ)")
        local.execute("INSERT INTO t VALUES (?)", [moment])
        print("local", local.execute("SELECT CAST(ts AS VARCHAR) FROM t").fetchone()[0])
        local.close()

        conn = connect_db({str(db_path)!r})
        conn.execute("CREATE TABLE t (ts TIMESTAMPTZ)")
        conn.execute("INSERT INTO t VALUES (?)", [moment])
        print("pinned", conn.execute("SELECT CAST(ts AS VARCHAR) FROM t").fetchone()[0])
        print("zone", conn.execute("SELECT current_setting('TimeZone')").fetchone()[0])
        conn.close()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        "local 2026-12-02 02:42:02+09",
        "pinned 2026-12-01 17:42:02+00",
        "zone UTC",
    ]


class _NoTransactionConnection:
    """Stub connection whose ``BEGIN`` fails before a transaction starts."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.closed = False

    def execute(self, sql: str, *args: object) -> None:
        self.calls.append(sql)
        raise RuntimeError("BEGIN blocked")

    def close(self) -> None:
        self.closed = True


def test_init_db_skips_rollback_when_begin_never_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _NoTransactionConnection()
    monkeypatch.setattr(db_module, "connect_db", lambda _path: fake)

    with pytest.raises(RuntimeError, match="BEGIN blocked"):
        init_db(tmp_path / "broken.duckdb")

    assert fake.closed is True
    assert fake.calls == ["BEGIN TRANSACTION"]


def test_init_db_closes_connection_on_ddl_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, duckdb.DuckDBPyConnection] = {}

    def spy(path: Path | str) -> duckdb.DuckDBPyConnection:
        conn = connect_db(path)
        captured["conn"] = conn
        return conn

    monkeypatch.setattr(db_module, "connect_db", spy)
    monkeypatch.setitem(db_module.DDL_STATEMENTS, "broken_table", "CREATE TABLE broken (")

    with pytest.raises(duckdb.ParserException):
        init_db(tmp_path / "broken.duckdb")

    with pytest.raises(duckdb.ConnectionException):
        captured["conn"].execute("SELECT 1")


class _FailingRollbackConnection:
    """Stub connection where the DDL fails and ``ROLLBACK`` fails too."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.closed = False

    def execute(self, sql: str, *args: object) -> None:
        self.calls.append(sql)
        if sql == "BEGIN TRANSACTION":
            return None
        if sql == "ROLLBACK":
            raise RuntimeError("ROLLBACK blocked")
        raise RuntimeError("DDL failed")

    def close(self) -> None:
        self.closed = True


def test_init_db_rollback_failure_does_not_mask_ddl_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FailingRollbackConnection()
    monkeypatch.setattr(db_module, "connect_db", lambda _path: fake)

    with pytest.raises(RuntimeError, match="DDL failed") as excinfo:
        init_db(tmp_path / "broken.duckdb")

    # The ROLLBACK failure must not replace the DDL error in the traceback.
    assert "ROLLBACK blocked" not in str(excinfo.value)
    assert fake.closed is True
    assert fake.calls[0] == "BEGIN TRANSACTION"
    assert fake.calls[-1] == "ROLLBACK"
