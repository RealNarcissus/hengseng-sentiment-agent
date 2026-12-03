"""Slice 4 orchestration: ablation evaluation, live forecasts, ledger writes.

Two evaluation regimes are produced from one causal feature matrix:

* ``full_history`` evaluates ``price_tech`` and ``sr_enhanced`` across every
  closed hourly bar, since neither depends on social data.
* ``matched_sentiment`` evaluates all four stages on the identical bars from the
  first close after the earliest extracted signal.

The final stage models are then fitted on all realised bars (target already
closed at ``as_of``) and used to write one forward ``n+1`` forecast per ticker
per stage into ``prediction_ledger``. The report is deterministic JSON; it
defaults to ``data/slice4_ablation.json`` (gitignored like every other generated
artifact under ``data/``) and can be redirected with ``report_path``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT
from ..storage.writers import upsert_rows
from ..time_utils import ensure_utc, utc_now
from ..universe import ASSETS
from .features import FEATURE_STAGES, aligned_sentiment_window_start, build_feature_matrix
from .models import (
    DEFAULT_COST_BPS,
    StageEvaluation,
    evaluate_stage,
    predict_stage,
    reconstruct_prediction,
)

DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "slice4_ablation.json"
LEDGER_CONFLICT_COLUMNS = (
    "symbol",
    "target_bar_open_utc",
    "model_stage",
    "model_version",
)
FULL_HISTORY_STAGES: tuple[str, ...] = ("price_tech", "sr_enhanced")
MATCHED_STAGES: tuple[str, ...] = FEATURE_STAGES


@dataclass(frozen=True)
class TrainingReport:
    """Structured result of one training/forecast run."""

    as_of_utc: datetime
    sentiment_window_start_utc: datetime
    model_version: str
    cost_bps: float
    evaluations: dict[str, dict[str, StageEvaluation]]
    forecasts: tuple[dict[str, Any], ...]
    ledger_rows_written: int
    report_path: Path | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of_utc": self.as_of_utc.isoformat(),
            "sentiment_window_start_utc": self.sentiment_window_start_utc.isoformat(),
            "model_version": self.model_version,
            "cost_bps": self.cost_bps,
            "regimes": {
                regime: {
                    stage: evaluation.to_dict()
                    for stage, evaluation in stages.items()
                }
                for regime, stages in self.evaluations.items()
            },
            "ledger": {
                "rows_written": self.ledger_rows_written,
                "forecasts": list(self.forecasts),
            },
        }


def _earliest_signal_published_at(
    conn: duckdb.DuckDBPyConnection,
    as_of_utc: datetime,
    symbols: tuple[str, ...],
) -> datetime:
    placeholders = ", ".join("?" for _ in symbols)
    row = conn.execute(
        "SELECT min(published_at) FROM extracted_signals "
        f"WHERE published_at <= ? AND symbol IN ({placeholders})",
        [as_of_utc, *symbols],
    ).fetchone()
    if row is None or row[0] is None:
        raise ValueError(
            f"No extracted_signals published at or before {as_of_utc.isoformat()}; "
            "run extract-signals before training the sentiment stages."
        )
    return ensure_utc(row[0])


def _prediction_id(
    symbol: str, target_bar_open_utc: datetime, stage: str, model_version: str
) -> str:
    key = "|".join(
        (
            symbol,
            ensure_utc(target_bar_open_utc).isoformat(),
            stage,
            model_version,
        )
    )
    return "pred_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


def _latest_rows(features: pd.DataFrame) -> pd.DataFrame:
    ordered = features.sort_values(
        ["symbol", "as_of_close_utc"], kind="mergesort"
    )
    latest = ordered.groupby("symbol", sort=False).tail(1).reset_index(drop=True)
    duplicated = latest["symbol"].duplicated()
    if duplicated.any():  # pragma: no cover - groupby tail guarantees uniqueness
        raise RuntimeError("Multiple latest bars found for a single ticker.")
    return latest


def _forecast_rows(
    latest: pd.DataFrame,
    evaluations: dict[str, dict[str, StageEvaluation]],
    *,
    as_of_utc: datetime,
    model_version: str,
    regime_for_stage: dict[str, str],
) -> list[dict[str, Any]]:
    forecasts: list[dict[str, Any]] = []
    for _, row in latest.iterrows():
        for stage in FEATURE_STAGES:
            regime = regime_for_stage[stage]
            evaluation = evaluations[regime][stage]
            prediction = float(
                predict_stage(evaluation, pd.DataFrame([row.to_dict()]))[0]
            )
            forecast = reconstruct_prediction(
                prediction,
                float(row["current_price"]),
                evaluation.residual_sigma,
                float(row["vol_24h"]),
            )
            target_open = ensure_utc(row["target_bar_open_utc"])
            target_close = ensure_utc(row["target_bar_close_utc"])
            as_of_close = ensure_utc(row["as_of_close_utc"])
            if target_open < as_of_close:
                raise RuntimeError(
                    f"{row['symbol']}: target bar opens {target_open.isoformat()} "
                    f"before the as-of close {as_of_close.isoformat()}."
                )
            if target_open < as_of_utc:
                raise ValueError(
                    f"{row['symbol']}: market data is stale at "
                    f"{as_of_utc.isoformat()} — latest closed bar is "
                    f"{as_of_close.isoformat()}, so next target bar already "
                    f"opened at {target_open.isoformat()}. Run market-sync first."
                )
            forecast_record = {
                "symbol": str(row["symbol"]),
                "exchange": str(row["exchange"]),
                "model_stage": stage,
                "model_version": model_version,
                "as_of_close_utc": as_of_close.isoformat(),
                "target_bar_open_utc": target_open.isoformat(),
                "target_bar_close_utc": target_close.isoformat(),
                "current_price": float(row["current_price"]),
                "pred_log_return": forecast.pred_log_return,
                "pred_price_next": forecast.pred_price_next,
                "pred_lower": forecast.pred_lower,
                "pred_upper": forecast.pred_upper,
                "position_side": forecast.position_side,
                "position_size": forecast.position_size,
            }
            forecasts.append(forecast_record)
    return forecasts


def run_training_and_predictions(
    conn: duckdb.DuckDBPyConnection,
    *,
    as_of_utc: datetime | str | None = None,
    model_version: str = "v1",
    cost_bps: float = DEFAULT_COST_BPS,
    report_path: Path | str | None = DEFAULT_REPORT_PATH,
    n_folds: int = 4,
    symbols: tuple[str, ...] | None = None,
) -> TrainingReport:
    """Run both ablations, fit final models and write ``n+1`` forecasts."""
    if not model_version.strip():
        raise ValueError("model_version cannot be blank.")
    if cost_bps < 0:
        raise ValueError(f"cost_bps must be non-negative, got {cost_bps}.")
    as_of = ensure_utc(as_of_utc) if as_of_utc is not None else utc_now()
    selected = symbols if symbols is not None else tuple(
        asset.symbol for asset in ASSETS
    )

    features = build_feature_matrix(conn, as_of_utc=as_of, symbols=selected)
    latest = _latest_rows(features)
    sentiment_start = aligned_sentiment_window_start(
        _earliest_signal_published_at(conn, as_of, selected),
        features["bar_end_utc"],
    )
    matched = features[features["as_of_close_utc"] >= sentiment_start].copy()
    if matched.empty:
        raise ValueError(
            "No bars close at or after the first signal; cannot run the "
            "matched_sentiment regime."
        )

    realised = features.loc[
        pd.to_numeric(features["target_log_return"], errors="coerce").notna()
    ].copy()
    if realised.empty:
        raise ValueError("No bars have a realized next-bar target at this cutoff.")
    if (realised["target_bar_close_utc"] > as_of).any():
        raise RuntimeError(
            "Realized training targets extend past as_of_utc; feature matrix "
            "leaked a future bar."
        )
    realised_matched = realised[realised["as_of_close_utc"] >= sentiment_start]

    evaluations: dict[str, dict[str, StageEvaluation]] = {
        "full_history": {},
        "matched_sentiment": {},
    }
    for stage in FULL_HISTORY_STAGES:
        evaluations["full_history"][stage] = evaluate_stage(
            realised, stage, cost_bps=cost_bps, n_folds=n_folds
        )
    for stage in MATCHED_STAGES:
        evaluations["matched_sentiment"][stage] = evaluate_stage(
            realised_matched, stage, cost_bps=cost_bps, n_folds=n_folds
        )

    regime_for_stage = {
        **{stage: "full_history" for stage in FULL_HISTORY_STAGES},
        **{stage: "matched_sentiment" for stage in MATCHED_STAGES},
    }
    forecast_records = _forecast_rows(
        latest,
        evaluations,
        as_of_utc=as_of,
        model_version=model_version,
        regime_for_stage=regime_for_stage,
    )

    ledger_rows = [
        {
            **record,
            "prediction_id": _prediction_id(
                record["symbol"],
                datetime.fromisoformat(record["target_bar_open_utc"]),
                record["model_stage"],
                model_version,
            ),
            "created_at": utc_now(),
        }
        for record in forecast_records
    ]
    written = upsert_rows(
        conn,
        "prediction_ledger",
        ledger_rows,
        conflict_columns=LEDGER_CONFLICT_COLUMNS,
    )

    resolved_report = Path(report_path) if report_path is not None else None
    report = TrainingReport(
        as_of_utc=as_of,
        sentiment_window_start_utc=sentiment_start,
        model_version=model_version,
        cost_bps=cost_bps,
        evaluations=evaluations,
        forecasts=tuple(forecast_records),
        ledger_rows_written=written,
        report_path=resolved_report,
    )
    if resolved_report is not None:
        resolved_report.parent.mkdir(parents=True, exist_ok=True)
        resolved_report.write_text(
            json.dumps(_json_safe(report.to_dict()), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return report


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def verify_prediction_ledger(conn: duckdb.DuckDBPyConnection) -> int:
    """Fill realized outcomes for unverified forecasts; idempotent.

    A forecast is verified only when the exact ``1h`` bar closing at
    ``target_bar_close_utc`` exists. Rows whose target is still in the future
    (or not ingested yet) stay ``NULL`` for the next run.
    """
    columns = [
        row[0]
        for row in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'main' AND table_name = 'prediction_ledger' "
            "ORDER BY ordinal_position"
        ).fetchall()
    ]
    pending = conn.execute(
        "SELECT * FROM prediction_ledger WHERE verified_at IS NULL "
        "ORDER BY target_bar_close_utc, symbol"
    ).fetchdf()
    if pending.empty:
        return 0
    verified_at = utc_now()
    updates: list[dict[str, Any]] = []
    for record in pending.to_dict("records"):
        close = conn.execute(
            "SELECT close FROM ohlcv_bars "
            "WHERE symbol = ? AND interval_minutes = 60 "
            "AND bar_start_utc = ? AND bar_end_utc = ?",
            [
                record["symbol"],
                record["target_bar_open_utc"],
                record["target_bar_close_utc"],
            ],
        ).fetchone()
        if close is None:
            continue
        actual_price = float(close[0])
        current_price = float(record["current_price"])
        if not math.isfinite(actual_price) or actual_price <= 0:
            raise ValueError(
                f"{record['symbol']}: invalid realized close {actual_price!r}."
            )
        updated = {column: record[column] for column in columns}
        updated["actual_price_next"] = actual_price
        updated["actual_log_return"] = math.log(actual_price / current_price)
        updated["verified_at"] = verified_at
        updates.append(updated)
    if not updates:
        return 0
    upsert_rows(
        conn,
        "prediction_ledger",
        updates,
        conflict_columns=LEDGER_CONFLICT_COLUMNS,
    )
    return len(updates)


__all__ = [
    "DEFAULT_REPORT_PATH",
    "MATCHED_STAGES",
    "TrainingReport",
    "run_training_and_predictions",
    "verify_prediction_ledger",
]
