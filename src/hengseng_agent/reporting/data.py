"""Pure data assembly for the Slice 5 HTML report.

This module never renders HTML. It reads the live DuckDB tables, the Slice 4
ablation JSON and the Slice 3 golden-eval baseline, then returns a fully
JSON-serializable payload. Rendering lives in :mod:`html_report`.

There are no silent fallbacks: a missing ablation report, a malformed golden
eval baseline, or a ``prediction_ledger`` without rows for the requested
``model_version`` all raise instead of producing placeholder numbers.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import duckdb

from ..analytics.support_resistance import compute_support_resistance
from ..config import PROJECT_ROOT
from ..modeling.features import (
    FEATURE_STAGES,
    MIN_RELEVANCE_CONFIDENCE,
    SENTIMENT_SOFT_CONVICTION,
)
from ..time_utils import ensure_utc, utc_now
from ..universe import ASSETS, ASSETS_BY_SYMBOL, get_exchange

DEFAULT_GOLDEN_EVAL_PATH = (
    PROJECT_ROOT / "src" / "hengseng_agent" / "extraction" / "golden_eval_baseline.json"
)

TRAJECTORY_BARS = 40
MAX_CITATIONS_PER_ASSET = 5
CITATION_RECENCY_HALF_LIFE_HOURS = 72.0
CROWD_LEVEL_VIEW_PCT = 0.10
HOURS_PER_TRADING_DAY = 6.0
AGGREGATE_NEUTRAL_BAND = 0.05
SOCIAL_SOURCES: tuple[str, ...] = ("lihkg", "naver", "telegram")

METRIC_KEYS: tuple[str, ...] = (
    "rmse",
    "zero_baseline_rmse",
    "price_mape_pct",
    "zero_baseline_mape_pct",
    "directional_accuracy",
    "spearman_ic",
    "spearman_pvalue",
    "gross_sharpe",
    "net_sharpe",
    "total_net_return",
    "hit_rate",
    "max_drawdown",
    "avg_turnover",
    "annualization_factor",
)
METRIC_SCOPES: tuple[str, ...] = ("pooled", "HKEX", "KRX")
ABLATION_REGIMES: dict[str, tuple[str, ...]] = {
    "full_history": ("price_tech", "sr_enhanced"),
    "matched_sentiment": FEATURE_STAGES,
}
EXCHANGE_ORDER: tuple[str, ...] = ("HKEX", "KRX")

PREDICTION_COLUMNS: tuple[str, ...] = (
    "prediction_id",
    "symbol",
    "exchange",
    "model_stage",
    "model_version",
    "as_of_close_utc",
    "target_bar_open_utc",
    "target_bar_close_utc",
    "current_price",
    "pred_log_return",
    "pred_price_next",
    "pred_lower",
    "pred_upper",
    "position_side",
    "position_size",
    "actual_price_next",
    "actual_log_return",
    "verified_at",
)


@dataclass(frozen=True)
class ReportResult:
    """Artifact returned by :func:`generate_report`."""

    path: Path
    assets: int
    predictions: int
    verified: int
    citations: int
    payload: dict[str, Any] = field(repr=False)


def _load_json_document(path: Path | str, label: str) -> dict[str, Any]:
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found at {resolved}.")
    try:
        document = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} at {resolved} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict) or not document:
        raise ValueError(f"{label} at {resolved} must be a non-empty JSON object.")
    return document


def _validate_ablation(document: dict[str, Any], path: Path | str) -> None:
    missing = [
        key
        for key in ("as_of_utc", "sentiment_window_start_utc", "cost_bps", "regimes")
        if key not in document
    ]
    if missing:
        raise ValueError(f"Ablation report at {path} is missing key(s): {missing}.")
    regimes = document["regimes"]
    if not isinstance(regimes, dict):
        raise ValueError(f"Ablation report at {path} has a non-object 'regimes'.")
    for regime, stages in ABLATION_REGIMES.items():
        if regime not in regimes or not isinstance(regimes[regime], dict):
            raise ValueError(f"Ablation report at {path} is missing regime {regime!r}.")
        for stage in stages:
            evaluation = regimes[regime].get(stage)
            if not isinstance(evaluation, dict):
                raise ValueError(
                    f"Ablation report at {path} is missing {regime}/{stage}."
                )
            metrics = evaluation.get("metrics")
            if not isinstance(metrics, dict):
                raise ValueError(
                    f"Ablation report at {path} has no metrics for {regime}/{stage}."
                )
            for scope in METRIC_SCOPES:
                scope_metrics = metrics.get(scope)
                if not isinstance(scope_metrics, dict):
                    raise ValueError(
                        f"Ablation report at {path} has no {scope} metrics for "
                        f"{regime}/{stage}."
                    )
                absent = [key for key in METRIC_KEYS if key not in scope_metrics]
                if absent:
                    raise ValueError(
                        f"Ablation report at {path} is missing metric(s) {absent} "
                        f"for {regime}/{stage}/{scope}."
                    )
    interaction = regimes["matched_sentiment"]["interaction"]
    if not isinstance(interaction.get("feature_importances"), dict):
        raise ValueError(
            f"Ablation report at {path} has no interaction feature importances."
        )
    for key in ("as_of_utc", "sentiment_window_start_utc"):
        ensure_utc(document[key])


def _require_mapping_keys(
    mapping: Any, required: tuple[str, ...], label: str
) -> dict[str, Any]:
    if not isinstance(mapping, dict):
        raise ValueError(f"{label} must be an object.")
    for key in required:
        if key not in mapping or mapping[key] is None:
            raise ValueError(f"{label} is missing required field {key!r}.")
    return mapping


def _validate_golden(document: dict[str, Any], path: Path | str) -> None:
    required = (
        "prompt_version",
        "captured_on",
        "dataset",
        "selected_model",
        "model_comparison",
        "relevance_gate",
        "extraction_backfill",
    )
    missing = [key for key in required if key not in document or document[key] is None]
    if missing:
        raise ValueError(f"Golden eval baseline at {path} is missing key(s): {missing}.")
    if not isinstance(document["prompt_version"], str) or not document["prompt_version"].strip():
        raise ValueError(f"Golden eval baseline at {path} has an invalid 'prompt_version'.")
    if not isinstance(document["captured_on"], str) or not document["captured_on"].strip():
        raise ValueError(f"Golden eval baseline at {path} has an invalid 'captured_on'.")
    _require_mapping_keys(
        document["dataset"],
        ("items", "dev", "held_out"),
        f"Golden eval baseline at {path} dataset",
    )
    selected = _require_mapping_keys(
        document["selected_model"],
        ("model", "overall", "dev", "held_out"),
        f"Golden eval baseline at {path} selected_model",
    )
    _require_mapping_keys(
        selected["overall"],
        ("items", "parsed", "schema_parse_rate"),
        f"Golden eval baseline at {path} selected_model.overall",
    )
    _require_mapping_keys(
        selected["dev"],
        (
            "items",
            "parsed",
            "schema_parse_rate",
            "direction_accuracy",
            "off_topic_accuracy",
            "price_recall",
        ),
        f"Golden eval baseline at {path} selected_model.dev",
    )
    _require_mapping_keys(
        selected["held_out"],
        (
            "items",
            "parsed",
            "schema_parse_rate",
            "direction_accuracy",
            "off_topic_accuracy",
        ),
        f"Golden eval baseline at {path} selected_model.held_out",
    )
    if not isinstance(document["model_comparison"], list):
        raise ValueError(
            f"Golden eval baseline at {path} has a non-list 'model_comparison'."
        )
    for index, entry in enumerate(document["model_comparison"]):
        _require_mapping_keys(
            entry,
            ("model", "status"),
            f"Golden eval baseline at {path} model_comparison[{index}]",
        )
    _require_mapping_keys(
        document["relevance_gate"],
        ("rule", "rationale", "total_signals", "retained", "retained_share"),
        f"Golden eval baseline at {path} relevance_gate",
    )
    backfill = _require_mapping_keys(
        document["extraction_backfill"],
        ("counting_unit", "pass_1", "pass_2", "final", "token_totals"),
        f"Golden eval baseline at {path} extraction_backfill",
    )
    _require_mapping_keys(
        backfill["pass_1"],
        ("queued", "extracted", "failed", "failure_types"),
        f"Golden eval baseline at {path} extraction_backfill.pass_1",
    )
    _require_mapping_keys(
        backfill["pass_2"],
        ("queued", "recovered", "failed", "note"),
        f"Golden eval baseline at {path} extraction_backfill.pass_2",
    )
    _require_mapping_keys(
        backfill["final"],
        ("extracted", "extracted_share"),
        f"Golden eval baseline at {path} extraction_backfill.final",
    )
    _require_mapping_keys(
        backfill["token_totals"],
        ("prompt_tokens", "completion_tokens"),
        f"Golden eval baseline at {path} extraction_backfill.token_totals",
    )


def _finite_float(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} is not a finite number: {value!r}.")
    return number


def _optional_float(value: Any, label: str) -> float | None:
    if value is None:
        return None
    return _finite_float(value, label)


def _iso(value: Any, label: str) -> str:
    return ensure_utc(value).isoformat()


def _load_predictions(
    conn: duckdb.DuckDBPyConnection, model_version: str
) -> dict[str, dict[str, dict[str, Any]]]:
    rows = conn.execute(
        f"SELECT {', '.join(PREDICTION_COLUMNS)} FROM prediction_ledger "
        "WHERE model_version = ? ORDER BY symbol, model_stage",
        [model_version],
    ).fetchall()
    if not rows:
        raise ValueError(
            f"prediction_ledger has no rows for model_version {model_version!r}; "
            "run train-predict for that version before rendering the report."
        )
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        record = dict(zip(PREDICTION_COLUMNS, row))
        symbol = str(record["symbol"])
        stage = str(record["model_stage"])
        if stage not in FEATURE_STAGES:
            raise ValueError(
                f"prediction_ledger contains unknown stage {stage!r} for {symbol}."
            )
        grouped.setdefault(symbol, {})[stage] = record

    for symbol, stages in grouped.items():
        missing = [stage for stage in FEATURE_STAGES if stage not in stages]
        if missing:
            raise ValueError(
                f"prediction_ledger is missing stage(s) {missing} for {symbol} "
                f"(model_version {model_version!r})."
            )
        as_ofs = {ensure_utc(stages[stage]["as_of_close_utc"]) for stage in FEATURE_STAGES}
        if len(as_ofs) != 1:
            raise ValueError(
                f"{symbol}: the four stages disagree on as_of_close_utc: "
                f"{sorted(item.isoformat() for item in as_ofs)}."
            )
        target_opens = {
            ensure_utc(stages[stage]["target_bar_open_utc"]) for stage in FEATURE_STAGES
        }
        if len(target_opens) != 1:
            raise ValueError(
                f"{symbol}: the four stages disagree on target_bar_open_utc: "
                f"{sorted(item.isoformat() for item in target_opens)}."
            )
    return grouped


def _load_bars(
    conn: duckdb.DuckDBPyConnection, symbol: str, as_of_utc: datetime
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT bar_end_utc, high, low, close
        FROM ohlcv_bars
        WHERE symbol = ? AND interval_minutes = 60 AND bar_end_utc <= ?
        ORDER BY bar_start_utc DESC
        LIMIT ?
        """,
        [symbol, as_of_utc, TRAJECTORY_BARS],
    ).fetchall()
    if not rows:
        raise ValueError(
            f"{symbol}: no closed 60m bars at or before {as_of_utc.isoformat()}; "
            "cannot render a price trajectory."
        )
    bars = [
        {
            "bar_end_utc": _iso(end, f"{symbol} bar_end_utc"),
            "high": _finite_float(high, f"{symbol} bar high"),
            "low": _finite_float(low, f"{symbol} bar low"),
            "close": _finite_float(close, f"{symbol} bar close"),
        }
        for end, high, low, close in rows
    ]
    bars.reverse()
    return bars


def _safe_url(value: Any) -> str | None:
    """Return ``value`` only when it is a clean absolute http(s) URL."""
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        return None
    try:
        parts = urlsplit(candidate)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https"):
        return None
    if not parts.netloc:
        return None
    return candidate


def _load_citations(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    as_of_utc: datetime,
    *,
    prompt_version: str,
) -> list[dict[str, Any]]:
    """Top cited signals, strictly gated on relevance, prompt version and time.

    Only display-safe columns are selected: ``raw_payload`` is never read.
    """
    post_rows = conn.execute(
        """
        SELECT e.signal_id, e.source, e.source_item_id, e.direction,
               e.sentiment_score, e.conviction, e.relevance_confidence,
               e.is_sarcastic, e.crowd_price_level, e.evidence, e.published_at,
               r.title, r.url, r.author
        FROM extracted_signals e
        JOIN raw_posts r
          ON r.source = e.source
         AND r.post_id = e.source_item_id
         AND r.symbol = e.symbol
        WHERE e.symbol = ?
          AND e.prompt_version = ?
          AND e.relevance_confidence >= ?
          AND e.published_at <= ?
        """,
        [symbol, prompt_version, MIN_RELEVANCE_CONFIDENCE, as_of_utc],
    ).fetchall()
    news_rows = conn.execute(
        """
        SELECT e.signal_id, e.source, e.source_item_id, e.direction,
               e.sentiment_score, e.conviction, e.relevance_confidence,
               e.is_sarcastic, e.crowd_price_level, e.evidence, e.published_at,
               n.title, n.url, n.source_name
        FROM extracted_signals e
        JOIN news_articles n
          ON n.article_id = e.source_item_id
         AND n.symbol = e.symbol
        WHERE e.symbol = ?
          AND e.source = 'exa'
          AND e.prompt_version = ?
          AND e.relevance_confidence >= ?
          AND e.published_at <= ?
        """,
        [symbol, prompt_version, MIN_RELEVANCE_CONFIDENCE, as_of_utc],
    ).fetchall()

    exchange = ASSETS_BY_SYMBOL[symbol].exchange
    local_zone = ZoneInfo(get_exchange(exchange).timezone)
    seen: set[tuple[str, str, str]] = set()
    citations: list[dict[str, Any]] = []
    for row in (*post_rows, *news_rows):
        (
            signal_id,
            source,
            source_item_id,
            direction,
            sentiment_score,
            conviction,
            relevance,
            is_sarcastic,
            crowd_price_level,
            evidence,
            published_at,
            title,
            url,
            origin,
        ) = row
        dedupe_key = (str(source), str(source_item_id), symbol)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        published_utc = ensure_utc(published_at)
        age_hours = max(0.0, (as_of_utc - published_utc).total_seconds() / 3600.0)
        recency = 0.5 ** (age_hours / CITATION_RECENCY_HALF_LIFE_HOURS)
        conviction_value = _finite_float(conviction, f"{symbol} conviction")
        relevance_value = _finite_float(relevance, f"{symbol} relevance_confidence")
        score = max(conviction_value, 0.1) * relevance_value + 0.1 * recency
        citations.append(
            {
                "signal_id": str(signal_id),
                "source": str(source),
                "direction": str(direction),
                "sentiment_score": _finite_float(
                    sentiment_score, f"{symbol} sentiment_score"
                ),
                "conviction": conviction_value,
                "relevance_confidence": relevance_value,
                "is_sarcastic": None if is_sarcastic is None else bool(is_sarcastic),
                "crowd_price_level": _optional_float(
                    crowd_price_level, f"{symbol} crowd_price_level"
                ),
                "evidence": None if evidence is None else str(evidence),
                "published_at_utc": published_utc.isoformat(),
                "published_at_local": published_utc.astimezone(local_zone).strftime(
                    "%Y-%m-%d %H:%M %Z"
                ),
                "title": None if title is None else str(title),
                "url": _safe_url(url),
                "origin": None if origin is None else str(origin),
                "rank_score": score,
            }
        )
    citations.sort(
        key=lambda item: (
            item["rank_score"],
            item["published_at_utc"],
            item["signal_id"],
        ),
        reverse=True,
    )
    return citations[:MAX_CITATIONS_PER_ASSET]


def _crowd_marker(citations: list[dict[str, Any]], current_price: float) -> float | None:
    if not math.isfinite(current_price) or current_price <= 0:
        return None
    candidates = [
        citation["crowd_price_level"]
        for citation in citations
        if citation["crowd_price_level"] is not None
        and abs(citation["crowd_price_level"] - current_price) / current_price
        <= CROWD_LEVEL_VIEW_PCT
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda price: abs(price - current_price))


def _load_social_summary(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    as_of_utc: datetime,
    *,
    prompt_version: str,
) -> dict[str, Any]:
    """Per-ticker causal mention volume, consensus sentiment and engagement."""
    raw_social_posts = int(
        conn.execute(
            "SELECT count(*) FROM raw_posts WHERE symbol = ? AND published_at <= ?",
            [symbol, as_of_utc],
        ).fetchone()[0]
    )
    eng_posts, likes, reposts, views, max_followers = conn.execute(
        """
        SELECT count(*),
               coalesce(sum(likes), 0),
               coalesce(sum(reposts), 0),
               coalesce(sum(views), 0),
               max(author_followers)
        FROM raw_posts
        WHERE symbol = ?
          AND published_at <= ?
          AND scraped_at <= ?
        """,
        [symbol, as_of_utc, as_of_utc],
    ).fetchone()

    sig_rows = conn.execute(
        """
        SELECT source, sentiment_score, direction, conviction, relevance_confidence
        FROM extracted_signals
        WHERE symbol = ?
          AND prompt_version = ?
          AND published_at <= ?
        """,
        [symbol, prompt_version, as_of_utc],
    ).fetchall()

    total_social_signals = 0
    relevant_social_signals = 0
    relevant_news_signals = 0
    bullish_count = 0
    bearish_count = 0
    neutral_count = 0
    weight_sum = 0.0
    weighted_sum = 0.0
    for source, sentiment_score, direction, conviction, relevance in sig_rows:
        src = str(source)
        is_social = src in SOCIAL_SOURCES
        if is_social:
            total_social_signals += 1
        rel = _finite_float(relevance, f"{symbol} relevance_confidence")
        if rel < MIN_RELEVANCE_CONFIDENCE:
            continue
        if is_social:
            relevant_social_signals += 1
        elif src == "exa":
            relevant_news_signals += 1
        dir_str = str(direction)
        if dir_str == "bullish":
            bullish_count += 1
        elif dir_str == "bearish":
            bearish_count += 1
        else:
            neutral_count += 1
        conv = _finite_float(conviction, f"{symbol} conviction")
        sent = _finite_float(sentiment_score, f"{symbol} sentiment_score")
        weight = max(conv, SENTIMENT_SOFT_CONVICTION) * rel
        weight_sum += weight
        weighted_sum += weight * sent

    weighted_sentiment = (weighted_sum / weight_sum) if weight_sum > 0 else None
    if weighted_sentiment is None:
        sentiment_direction = "neutral"
    elif weighted_sentiment > AGGREGATE_NEUTRAL_BAND:
        sentiment_direction = "bullish"
    elif weighted_sentiment < -AGGREGATE_NEUTRAL_BAND:
        sentiment_direction = "bearish"
    else:
        sentiment_direction = "neutral"

    return {
        "raw_social_posts": raw_social_posts,
        "total_social_signals": total_social_signals,
        "relevant_social_signals": relevant_social_signals,
        "relevant_news_signals": relevant_news_signals,
        "total_relevant_mentions": relevant_social_signals + relevant_news_signals,
        "bullish_count": bullish_count,
        "bearish_count": bearish_count,
        "neutral_count": neutral_count,
        "weighted_sentiment_score": weighted_sentiment,
        "sentiment_direction": sentiment_direction,
        "causal_engagement_posts": int(eng_posts),
        "causal_likes": int(likes),
        "causal_reposts": int(reposts),
        "causal_views": int(views),
        "max_author_followers": None if max_followers is None else int(max_followers),
    }


def _asset_sort_key(asset: dict[str, Any]) -> tuple[int, float, float, str]:
    social = asset["social_summary"]
    score = social["weighted_sentiment_score"]
    magnitude = abs(score) if score is not None else 0.0
    signed = score if score is not None else 0.0
    return (
        -int(social["relevant_social_signals"]),
        -magnitude,
        -signed,
        str(asset["symbol"]),
    )


def _ablation_summary(document: dict[str, Any], asset_count: int) -> dict[str, Any]:
    regimes: dict[str, dict[str, Any]] = {}
    for regime, stages in document["regimes"].items():
        regimes[regime] = {}
        for stage, evaluation in stages.items():
            regimes[regime][stage] = {
                "stage": stage,
                "features": list(evaluation.get("features") or []),
                "training_rows": evaluation.get("training_rows"),
                "evaluated_rows": evaluation.get("evaluated_rows"),
                "evaluated_timestamps": evaluation.get("evaluated_timestamps"),
                "residual_sigma": evaluation.get("residual_sigma"),
                "metrics": {
                    scope: {
                        "n_rows": evaluation["metrics"][scope]["n_rows"],
                        **{
                            key: evaluation["metrics"][scope][key]
                            for key in METRIC_KEYS
                        },
                    }
                    for scope in METRIC_SCOPES
                },
            }
    importances = document["regimes"]["matched_sentiment"]["interaction"][
        "feature_importances"
    ]
    ranked_importances = sorted(
        ((str(name), float(value)) for name, value in importances.items()),
        key=lambda item: item[1],
        reverse=True,
    )
    matched = document["regimes"]["matched_sentiment"]["interaction"]["metrics"]["pooled"]
    n_rows = int(matched["n_rows"])
    bars_per_asset = n_rows / asset_count if asset_count else 0.0
    approx_days = (
        max(1, round(bars_per_asset / HOURS_PER_TRADING_DAY)) if bars_per_asset else 0
    )
    return {
        "as_of_utc": ensure_utc(document["as_of_utc"]).isoformat(),
        "sentiment_window_start_utc": ensure_utc(
            document["sentiment_window_start_utc"]
        ).isoformat(),
        "model_version": document.get("model_version"),
        "cost_bps": float(document["cost_bps"]),
        "regimes": regimes,
        "interaction_feature_importances": ranked_importances[:10],
        "matched_sentiment_note": {
            "n_rows": n_rows,
            "n_timestamps": int(matched["n_timestamps"]),
            "assets": asset_count,
            "bars_per_asset": round(bars_per_asset, 1),
            "approx_trading_days": approx_days,
            "window_start_utc": ensure_utc(
                document["sentiment_window_start_utc"]
            ).isoformat(),
            "as_of_utc": ensure_utc(document["as_of_utc"]).isoformat(),
            "cost_bps": float(document["cost_bps"]),
        },
    }


def _live_telemetry(
    conn: duckdb.DuckDBPyConnection, model_version: str
) -> dict[str, Any]:
    total, relevant, prompt_tokens, completion_tokens = conn.execute(
        """
        SELECT count(*),
               count(*) FILTER (WHERE relevance_confidence >= ?),
               coalesce(sum(prompt_tokens), 0),
               coalesce(sum(completion_tokens), 0)
        FROM extracted_signals
        """,
        [MIN_RELEVANCE_CONFIDENCE],
    ).fetchone()
    total = int(total)
    relevant = int(relevant)
    per_source = [
        {
            "source": str(source),
            "exchange": str(exchange),
            "total": int(source_total),
            "relevant": int(source_relevant),
            "share": (int(source_relevant) / int(source_total)) if source_total else 0.0,
        }
        for source, exchange, source_total, source_relevant in conn.execute(
            """
            SELECT source, exchange, count(*),
                   count(*) FILTER (WHERE relevance_confidence >= ?)
            FROM extracted_signals
            GROUP BY source, exchange
            ORDER BY source, exchange
            """,
            [MIN_RELEVANCE_CONFIDENCE],
        ).fetchall()
    ]
    failed_total = int(
        conn.execute("SELECT count(*) FROM failed_extractions").fetchone()[0]
    )
    failure_types = [
        {"error_type": str(error_type), "count": int(count)}
        for error_type, count in conn.execute(
            "SELECT error_type, count(*) FROM failed_extractions "
            "GROUP BY error_type ORDER BY count(*) DESC, error_type"
        ).fetchall()
    ]
    verified = int(
        conn.execute(
            "SELECT count(*) FROM prediction_ledger "
            "WHERE model_version = ? AND verified_at IS NOT NULL",
            [model_version],
        ).fetchone()[0]
    )
    return {
        "total_signals": total,
        "relevant_signals": relevant,
        "excluded_signals": total - relevant,
        "relevant_share": (relevant / total) if total else 0.0,
        "per_source": per_source,
        "failed_extractions": failed_total,
        "failure_types": failure_types,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "verified_predictions": verified,
    }


def _settlement_summary(assets: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute live verified scoreboard metrics across asset predictions."""
    total_predictions = sum(len(asset["predictions"]) for asset in assets)
    by_stage: dict[str, dict[str, Any]] = {}
    verified_total = 0

    for stage in FEATURE_STAGES:
        rows = [
            asset["predictions"][stage]
            for asset in assets
            if stage in asset["predictions"]
        ]
        settled = [
            row
            for row in rows
            if row["verified_at"] is not None
            and row["actual_price_next"] is not None
            and row["actual_log_return"] is not None
        ]
        n_settled = len(settled)
        if stage == FEATURE_STAGES[0]:
            verified_total = 0
        verified_total += n_settled

        if not settled:
            by_stage[stage] = {
                "total": len(rows),
                "verified": 0,
                "sign_hits": 0,
                "sign_total": 0,
                "sign_accuracy": None,
                "traded_hits": 0,
                "traded_total": 0,
                "traded_accuracy": None,
                "pi_hits": 0,
                "pi_total": 0,
                "pi_coverage": None,
                "rmse": None,
                "zero_rmse": None,
                "price_mape_pct": None,
                "zero_mape_pct": None,
                "ew_gross_return": None,
            }
            continue

        sq_errors: list[float] = []
        zero_sq: list[float] = []
        mape_terms: list[float] = []
        zero_mape_terms: list[float] = []
        gross_returns: list[float] = []
        sign_hits = 0
        sign_total = 0
        traded_hits = 0
        traded_total = 0
        pi_hits = 0
        pi_total = 0

        for row in settled:
            pred_r = float(row["pred_log_return"])
            act_r = float(row["actual_log_return"])
            act_p = float(row["actual_price_next"])
            sq_errors.append((act_r - pred_r) ** 2)
            zero_sq.append(act_r ** 2)
            mape_terms.append(abs(math.expm1(pred_r - act_r)) * 100.0)
            zero_mape_terms.append(abs(math.expm1(-act_r)) * 100.0)
            if pred_r != 0.0 and act_r != 0.0:
                sign_total += 1
                if (pred_r > 0.0 and act_r > 0.0) or (pred_r < 0.0 and act_r < 0.0):
                    sign_hits += 1
            side = str(row["position_side"])
            if side in ("long", "short"):
                traded_total += 1
                if (side == "long" and act_r > 0.0) or (side == "short" and act_r < 0.0):
                    traded_hits += 1
                pos = 1.0 if side == "long" else -1.0
            else:
                pos = 0.0
            gross_returns.append(pos * math.expm1(act_r))
            lo = row.get("pred_lower")
            hi = row.get("pred_upper")
            if lo is not None and hi is not None:
                pi_total += 1
                if float(lo) <= act_p <= float(hi):
                    pi_hits += 1

        by_stage[stage] = {
            "total": len(rows),
            "verified": n_settled,
            "sign_hits": sign_hits,
            "sign_total": sign_total,
            "sign_accuracy": (sign_hits / sign_total) if sign_total else None,
            "traded_hits": traded_hits,
            "traded_total": traded_total,
            "traded_accuracy": (traded_hits / traded_total) if traded_total else None,
            "pi_hits": pi_hits,
            "pi_total": pi_total,
            "pi_coverage": (pi_hits / pi_total) if pi_total else None,
            "rmse": math.sqrt(sum(sq_errors) / n_settled),
            "zero_rmse": math.sqrt(sum(zero_sq) / n_settled),
            "price_mape_pct": sum(mape_terms) / n_settled,
            "zero_mape_pct": sum(zero_mape_terms) / n_settled,
            "ew_gross_return": sum(gross_returns) / n_settled,
        }

    return {
        "total_predictions": total_predictions,
        "verified_predictions": verified_total,
        "pending_predictions": total_predictions - verified_total,
        "by_stage": by_stage,
    }


def _telemetry(
    conn: duckdb.DuckDBPyConnection,
    golden: dict[str, Any],
    model_version: str,
) -> dict[str, Any]:
    live = _live_telemetry(conn, model_version)
    gate = golden["relevance_gate"]
    mismatches: list[str] = []
    golden_total = gate.get("total_signals")
    golden_retained = gate.get("retained")
    if golden_total is not None and int(golden_total) != live["total_signals"]:
        mismatches.append(
            f"golden_eval total_signals={int(golden_total)} vs live="
            f"{live['total_signals']}"
        )
    if golden_retained is not None and int(golden_retained) != live["relevant_signals"]:
        mismatches.append(
            f"golden_eval retained={int(golden_retained)} vs live="
            f"{live['relevant_signals']}"
        )
    return {"golden_eval": golden, "live": live, "mismatches": mismatches}


def build_report_payload(
    conn: duckdb.DuckDBPyConnection,
    *,
    ablation_report_path: Path | str,
    golden_eval_path: Path | str = DEFAULT_GOLDEN_EVAL_PATH,
    model_version: str = "v1",
    generated_at_utc: datetime | str | None = None,
) -> dict[str, Any]:
    """Assemble the complete, JSON-serializable report payload."""
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string.")
    ablation = _load_json_document(ablation_report_path, "Ablation report")
    _validate_ablation(ablation, ablation_report_path)
    golden = _load_json_document(golden_eval_path, "Golden eval baseline")
    _validate_golden(golden, golden_eval_path)

    predictions = _load_predictions(conn, model_version)
    ablation_version = ablation.get("model_version")
    if ablation_version is not None and str(ablation_version) != model_version:
        raise ValueError(
            f"Ablation report at {ablation_report_path} was produced for "
            f"model_version {ablation_version!r}, but the requested ledger "
            f"model_version is {model_version!r}."
        )
    generated = (
        ensure_utc(generated_at_utc) if generated_at_utc is not None else utc_now()
    )

    assets: list[dict[str, Any]] = []
    for asset in ASSETS:
        symbol = asset.symbol
        stages = predictions.get(symbol)
        if stages is None:
            raise ValueError(
                f"prediction_ledger has no rows for {symbol} at model_version "
                f"{model_version!r}; refusing to render a partial report."
            )
        as_of_close = ensure_utc(stages["interaction"]["as_of_close_utc"])
        bars = _load_bars(conn, symbol, as_of_close)
        summary = compute_support_resistance(conn, symbol, as_of_close)
        citations = _load_citations(
            conn,
            symbol,
            as_of_close,
            prompt_version=str(golden["prompt_version"]),
        )
        social_summary = _load_social_summary(
            conn,
            symbol,
            as_of_close,
            prompt_version=str(golden["prompt_version"]),
        )

        stage_payloads: dict[str, Any] = {}
        for stage in FEATURE_STAGES:
            record = stages[stage]
            stage_payloads[stage] = {
                "model_stage": stage,
                "as_of_close_utc": _iso(
                    record["as_of_close_utc"], f"{symbol} as_of_close_utc"
                ),
                "target_bar_open_utc": _iso(
                    record["target_bar_open_utc"], f"{symbol} target_bar_open_utc"
                ),
                "target_bar_close_utc": _iso(
                    record["target_bar_close_utc"], f"{symbol} target_bar_close_utc"
                ),
                "current_price": _finite_float(
                    record["current_price"], f"{symbol} current_price"
                ),
                "pred_log_return": _finite_float(
                    record["pred_log_return"], f"{symbol} pred_log_return"
                ),
                "pred_price_next": _finite_float(
                    record["pred_price_next"], f"{symbol} pred_price_next"
                ),
                "pred_lower": _optional_float(
                    record["pred_lower"], f"{symbol} pred_lower"
                ),
                "pred_upper": _optional_float(
                    record["pred_upper"], f"{symbol} pred_upper"
                ),
                "position_side": str(record["position_side"]),
                "position_size": _finite_float(
                    record["position_size"], f"{symbol} position_size"
                ),
                "actual_price_next": _optional_float(
                    record["actual_price_next"], f"{symbol} actual_price_next"
                ),
                "actual_log_return": _optional_float(
                    record["actual_log_return"], f"{symbol} actual_log_return"
                ),
                "verified_at": (
                    None
                    if record["verified_at"] is None
                    else _iso(record["verified_at"], f"{symbol} verified_at")
                ),
            }

        last_close = bars[-1]["close"]
        assets.append(
            {
                "symbol": symbol,
                "exchange": asset.exchange.value,
                "name_en": asset.name_en,
                "name_local": asset.name_local,
                "local_code": asset.local_code,
                "currency": get_exchange(asset.exchange).currency,
                "timezone": get_exchange(asset.exchange).timezone,
                "as_of_close_utc": as_of_close.isoformat(),
                "last_close": last_close,
                "bars": bars,
                "support_resistance": {
                    "current_price": _finite_float(
                        summary.current_price, f"{symbol} S/R current_price"
                    ),
                    "reference_interval_minutes": summary.reference_interval_minutes,
                    "atr_14": summary.atr_14,
                    "nearest_support": summary.nearest_support,
                    "nearest_resistance": summary.nearest_resistance,
                    "dist_to_support_pct": summary.dist_to_support_pct,
                    "dist_to_resistance_pct": summary.dist_to_resistance_pct,
                    "supports": [
                        {
                            "price": level.price,
                            "method": level.method,
                            "strength": level.strength,
                            "touches": level.touches,
                        }
                        for level in summary.supports
                    ],
                    "resistances": [
                        {
                            "price": level.price,
                            "method": level.method,
                            "strength": level.strength,
                            "touches": level.touches,
                        }
                        for level in summary.resistances
                    ],
                },
                "predictions": stage_payloads,
                "citations": citations,
                "crowd_price_level": _crowd_marker(citations, last_close),
                "social_summary": social_summary,
            }
        )

    sorted_assets: list[dict[str, Any]] = []
    for code in EXCHANGE_ORDER:
        group = sorted(
            (asset for asset in assets if asset["exchange"] == code),
            key=_asset_sort_key,
        )
        for rank, item in enumerate(group, start=1):
            item["exchange_rank"] = rank
        sorted_assets.extend(group)
    assets = sorted_assets

    by_exchange = {
        code: [asset["symbol"] for asset in assets if asset["exchange"] == code]
        for code in EXCHANGE_ORDER
    }

    return {
        "generated_at_utc": generated.isoformat(),
        "model_version": model_version,
        "universe": {
            "assets": len(assets),
            "by_exchange": by_exchange,
            "currency_by_exchange": {
                code: get_exchange(code).currency for code in EXCHANGE_ORDER
            },
        },
        "assets": assets,
        "ablation": _ablation_summary(ablation, len(assets)),
        "telemetry": _telemetry(conn, golden, model_version),
        "settlement": _settlement_summary(assets),
    }


__all__ = [
    "DEFAULT_GOLDEN_EVAL_PATH",
    "MAX_CITATIONS_PER_ASSET",
    "MIN_RELEVANCE_CONFIDENCE",
    "ReportResult",
    "TRAJECTORY_BARS",
    "build_report_payload",
]
