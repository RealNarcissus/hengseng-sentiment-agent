"""DuckDB schema for the HengSeng sentiment pipeline.

Every timestamp column uses DuckDB's native ``TIMESTAMPTZ`` so that offsets
survive storage and round-trip back as timezone-aware values. Tables are
created idempotently; no destructive migrations live here.
"""

from __future__ import annotations

TABLE_NAMES: tuple[str, ...] = (
    "ohlcv_bars",
    "raw_posts",
    "news_articles",
    "extracted_signals",
    "failed_extractions",
    "support_resistance_levels",
    "prediction_ledger",
)

_OHLCV_BARS = """
CREATE TABLE IF NOT EXISTS ohlcv_bars (
    symbol VARCHAR NOT NULL,
    exchange VARCHAR NOT NULL,
    interval_minutes INTEGER NOT NULL,
    bar_start_utc TIMESTAMPTZ NOT NULL,
    bar_end_utc TIMESTAMPTZ NOT NULL,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,
    adjusted_close DOUBLE,
    volume BIGINT,
    source VARCHAR NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (symbol, interval_minutes, bar_start_utc),
    CHECK (bar_end_utc > bar_start_utc),
    CHECK (interval_minutes > 0),
    CHECK (open > 0 AND high > 0 AND low > 0 AND close > 0 AND high >= low)
)
"""

_RAW_POSTS = """
CREATE TABLE IF NOT EXISTS raw_posts (
    source VARCHAR NOT NULL,
    post_id VARCHAR NOT NULL,
    exchange VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    title VARCHAR,
    text VARCHAR,
    author VARCHAR,
    author_id VARCHAR,
    author_followers BIGINT,
    url VARCHAR,
    published_at TIMESTAMPTZ NOT NULL,
    scraped_at TIMESTAMPTZ NOT NULL,
    likes BIGINT,
    dislikes BIGINT,
    reposts BIGINT,
    replies BIGINT,
    views BIGINT,
    is_holder_verified BOOLEAN,
    language VARCHAR,
    raw_payload JSON,
    PRIMARY KEY (source, post_id, symbol)
)
"""

_NEWS_ARTICLES = """
CREATE TABLE IF NOT EXISTS news_articles (
    article_id VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    exchange VARCHAR NOT NULL,
    title VARCHAR,
    url VARCHAR NOT NULL,
    source_name VARCHAR,
    author VARCHAR,
    summary VARCHAR,
    text VARCHAR,
    published_at TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    exa_score DOUBLE,
    search_query VARCHAR,
    raw_payload JSON,
    PRIMARY KEY (article_id, symbol)
)
"""

_EXTRACTED_SIGNALS = """
CREATE TABLE IF NOT EXISTS extracted_signals (
    signal_id VARCHAR PRIMARY KEY,
    source VARCHAR NOT NULL,
    source_item_id VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    exchange VARCHAR NOT NULL,
    sentiment_score DOUBLE NOT NULL,
    direction VARCHAR NOT NULL,
    conviction DOUBLE NOT NULL,
    relevance_confidence DOUBLE NOT NULL,
    crowd_price_level DOUBLE,
    is_sarcastic BOOLEAN,
    catalyst_type VARCHAR,
    evidence VARCHAR,
    prompt_version VARCHAR NOT NULL,
    model VARCHAR,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    published_at TIMESTAMPTZ NOT NULL,
    extracted_at TIMESTAMPTZ NOT NULL,
    UNIQUE (source, source_item_id, symbol, prompt_version),
    CHECK (sentiment_score >= -1.0 AND sentiment_score <= 1.0),
    CHECK (conviction >= 0.0 AND conviction <= 1.0),
    CHECK (relevance_confidence >= 0.0 AND relevance_confidence <= 1.0),
    CHECK (direction IN ('bullish', 'bearish', 'neutral'))
)
"""

_FAILED_EXTRACTIONS = """
CREATE TABLE IF NOT EXISTS failed_extractions (
    failure_id VARCHAR PRIMARY KEY,
    source VARCHAR NOT NULL,
    source_item_id VARCHAR,
    symbol VARCHAR,
    exchange VARCHAR,
    finish_reason VARCHAR,
    error_type VARCHAR NOT NULL,
    error_message VARCHAR NOT NULL,
    raw_response VARCHAR,
    failed_at TIMESTAMPTZ NOT NULL
)
"""

_SUPPORT_RESISTANCE_LEVELS = """
CREATE TABLE IF NOT EXISTS support_resistance_levels (
    level_id VARCHAR PRIMARY KEY,
    symbol VARCHAR NOT NULL,
    exchange VARCHAR NOT NULL,
    as_of_utc TIMESTAMPTZ NOT NULL,
    level_price DOUBLE NOT NULL,
    level_type VARCHAR NOT NULL,
    method VARCHAR NOT NULL,
    strength DOUBLE NOT NULL,
    touches INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
)
"""

_PREDICTION_LEDGER = """
CREATE TABLE IF NOT EXISTS prediction_ledger (
    prediction_id VARCHAR PRIMARY KEY,
    symbol VARCHAR NOT NULL,
    exchange VARCHAR NOT NULL,
    model_stage VARCHAR NOT NULL,
    model_version VARCHAR NOT NULL,
    as_of_close_utc TIMESTAMPTZ NOT NULL,
    target_bar_open_utc TIMESTAMPTZ NOT NULL,
    target_bar_close_utc TIMESTAMPTZ NOT NULL,
    current_price DOUBLE NOT NULL,
    pred_log_return DOUBLE NOT NULL,
    pred_price_next DOUBLE NOT NULL,
    pred_lower DOUBLE,
    pred_upper DOUBLE,
    position_side VARCHAR NOT NULL,
    position_size DOUBLE NOT NULL,
    actual_price_next DOUBLE,
    actual_log_return DOUBLE,
    verified_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL,
    UNIQUE (symbol, target_bar_open_utc, model_stage, model_version),
    CHECK (target_bar_close_utc > target_bar_open_utc),
    CHECK (target_bar_open_utc >= as_of_close_utc),
    CHECK (pred_lower IS NULL OR pred_upper IS NULL OR pred_lower <= pred_upper),
    CHECK (position_side IN ('long', 'short', 'flat'))
)
"""

DDL_STATEMENTS: dict[str, str] = {
    "ohlcv_bars": _OHLCV_BARS,
    "raw_posts": _RAW_POSTS,
    "news_articles": _NEWS_ARTICLES,
    "extracted_signals": _EXTRACTED_SIGNALS,
    "failed_extractions": _FAILED_EXTRACTIONS,
    "support_resistance_levels": _SUPPORT_RESISTANCE_LEVELS,
    "prediction_ledger": _PREDICTION_LEDGER,
}

if tuple(DDL_STATEMENTS) != TABLE_NAMES:
    raise RuntimeError("TABLE_NAMES and DDL_STATEMENTS are out of sync.")
