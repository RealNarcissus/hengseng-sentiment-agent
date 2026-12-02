"""Database connection bootstrap for DuckDB."""

from __future__ import annotations

import contextlib
from pathlib import Path

import duckdb

from .schema import DDL_STATEMENTS


def connect_db(db_path: Path | str) -> duckdb.DuckDBPyConnection:
    """Open ``db_path`` with the session pinned to UTC.

    Creates the parent directory when the path is a file (``:memory:`` needs
    none) so callers never have to prepare the filesystem themselves. The
    caller owns the returned connection and should close it.
    """
    path = Path(db_path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)

    conn = duckdb.connect(str(path))
    try:
        # Pin the session timezone so TIMESTAMPTZ values render as UTC instead
        # of the host machine's local timezone.
        conn.execute("SET TimeZone='UTC'")
    except Exception:
        conn.close()
        raise
    return conn


def init_db(db_path: Path | str) -> duckdb.DuckDBPyConnection:
    """Open ``db_path`` and create every table if missing.

    DDL runs inside a single transaction so a partial schema is never left
    behind. On failure the original exception is re-raised and the connection
    is always closed; ``ROLLBACK`` only runs when ``BEGIN`` succeeded, because
    DuckDB raises when rolling back with no active transaction. A failing
    ``ROLLBACK``/``close`` is suppressed so it can never mask the DDL error that
    triggered the cleanup.
    """
    conn = connect_db(db_path)
    in_tx = False
    try:
        conn.execute("BEGIN TRANSACTION")
        in_tx = True
        for statement in DDL_STATEMENTS.values():
            conn.execute(statement)
        conn.execute("COMMIT")
        in_tx = False
    except Exception:
        if in_tx:
            with contextlib.suppress(Exception):
                conn.execute("ROLLBACK")
        with contextlib.suppress(Exception):
            conn.close()
        raise
    return conn
