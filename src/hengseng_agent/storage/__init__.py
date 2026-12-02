"""Storage layer: DuckDB schema, connection helpers, and the write boundary."""

from .db import connect_db, init_db
from .schema import DDL_STATEMENTS, TABLE_NAMES
from .writers import (
    ExtractedSignalRow,
    FailedExtractionRow,
    NewsArticleRow,
    OhlcvBarRow,
    PredictionLedgerRow,
    RawPostRow,
    SupportResistanceLevelRow,
    TableName,
    insert_rows,
    upsert_rows,
)

__all__ = [
    "DDL_STATEMENTS",
    "TABLE_NAMES",
    "ExtractedSignalRow",
    "FailedExtractionRow",
    "NewsArticleRow",
    "OhlcvBarRow",
    "PredictionLedgerRow",
    "RawPostRow",
    "SupportResistanceLevelRow",
    "TableName",
    "connect_db",
    "init_db",
    "insert_rows",
    "upsert_rows",
]
