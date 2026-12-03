"""Walk-forward leakage, reconstruction, ledger and pipeline tests (offline)."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pytest

from hengseng_agent.ingestion.market import bar_span_local
from hengseng_agent.modeling.features import FEATURE_COLUMNS, FEATURE_STAGES
from hengseng_agent.modeling.models import (
    MIN_TRAIN_ROWS,
    _metric_block,
    evaluate_stage,
    make_walk_forward_folds,
    predict_stage,
    reconstruct_prediction,
)
from hengseng_agent.modeling.pipeline import (
    run_training_and_predictions,
    verify_prediction_ledger,
)
from hengseng_agent.storage.db import init_db
from hengseng_agent.storage.writers import upsert_rows
from hengseng_agent.universe import ExchangeCode

UTC = timezone.utc
SYMBOLS = ("0700.HK", "9988.HK", "005930.KS")


def synthetic_frame(
    timestamps: pd.DatetimeIndex,
    symbols: tuple[str, ...] = SYMBOLS,
    *,
    seed: int = 7,
) -> pd.DataFrame:
    """A frame with every stage column, a learnable target and no NaNs."""
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    for timestamp in timestamps:
        for symbol in symbols:
            records.append(
                {
                    "symbol": symbol,
                    "exchange": "HKEX" if symbol.endswith(".HK") else "KRX",
                    "as_of_close_utc": timestamp,
                    "target_bar_open_utc": timestamp,
                    "target_bar_close_utc": timestamp + pd.Timedelta(hours=1),
                    "current_price": 100.0,
                    "vol_24h": 0.008,
                }
            )
    frame = pd.DataFrame(records)
    values = rng.normal(size=(len(frame), len(FEATURE_COLUMNS["interaction"])))
    for index, column in enumerate(FEATURE_COLUMNS["interaction"]):
        frame[column] = values[:, index]
    frame["target_log_return"] = (
        0.002 * frame["ret_1h"] + rng.normal(scale=0.01, size=len(frame))
    )
    return frame


def test_walk_forward_is_purged_embargoed_and_expanding() -> None:
    timestamps = pd.date_range("2026-09-01", periods=240, freq="h", tz="UTC")
    frame = synthetic_frame(timestamps)
    folds = make_walk_forward_folds(frame, n_folds=4)
    assert len(folds) == 4

    train_sizes = [len(fold.train_idx) for fold in folds]
    assert train_sizes == sorted(train_sizes)
    assert all(later > earlier for earlier, later in zip(train_sizes, train_sizes[1:]))

    seen_timestamps: list[pd.Timestamp] = []
    for fold in folds:
        train = frame.iloc[fold.train_idx]
        test = frame.iloc[fold.test_idx]
        test_start = pd.Timestamp(fold.test_start_utc)
        assert fold.train_cutoff_utc == fold.test_start_utc - timedelta(hours=2)
        assert (train["target_bar_close_utc"] < test_start).all()
        assert (
            train["target_bar_close_utc"]
            <= pd.Timestamp(fold.train_cutoff_utc)
        ).all()
        assert (test["as_of_close_utc"] >= test_start).all()
        if fold.test_end_utc is not None:
            assert (test["as_of_close_utc"] < pd.Timestamp(fold.test_end_utc)).all()
        # A whole cross-section at one timestamp always shares a fold.
        grouped = test.groupby("as_of_close_utc")["symbol"].nunique()
        assert grouped.max() <= len(SYMBOLS)
        seen_timestamps.extend(test["as_of_close_utc"].unique().tolist())

    assert len(seen_timestamps) == len(set(seen_timestamps))
    assert len(set(seen_timestamps)) == len(timestamps) - len(timestamps) // 2

    with pytest.raises(ValueError, match="at least 1"):
        make_walk_forward_folds(frame, purge_bars=0)
    with pytest.raises(ValueError, match="at least 1"):
        make_walk_forward_folds(frame, embargo_bars=0)


def test_small_samples_are_skipped_not_crashed() -> None:
    timestamps = pd.date_range("2026-09-01", periods=30, freq="h", tz="UTC")
    frame = synthetic_frame(timestamps, symbols=("0700.HK",))
    evaluation = evaluate_stage(frame, "price_tech", n_folds=4)
    assert evaluation.metrics["pooled"]["n_rows"] == 0
    assert evaluation.skipped_folds >= 1
    assert evaluation.model is None
    assert evaluation.training_rows < MIN_TRAIN_ROWS
    assert evaluation.metrics["pooled"]["rmse"] is None
    with pytest.raises(ValueError, match="no fitted model"):
        predict_stage(evaluation, frame.iloc[[0]])


def test_evaluation_reports_every_documented_metric() -> None:
    timestamps = pd.date_range("2026-09-01", periods=220, freq="h", tz="UTC")
    frame = synthetic_frame(timestamps)
    evaluation = evaluate_stage(frame, "price_tech")
    expected = {
        "rmse",
        "mae",
        "zero_baseline_rmse",
        "price_mape_pct",
        "zero_baseline_mape_pct",
        "directional_accuracy",
        "spearman_ic",
        "spearman_pvalue",
        "gross_sharpe",
        "net_sharpe",
        "hit_rate",
        "max_drawdown",
        "avg_turnover",
        "total_net_return",
    }
    for scope in ("pooled", "HKEX", "KRX"):
        assert expected <= set(evaluation.metrics[scope])
    pooled = evaluation.metrics["pooled"]
    assert pooled["n_rows"] > 0
    assert pooled["zero_baseline_rmse"] > 0
    assert pooled["price_mape_pct"] > 0
    assert pooled["zero_baseline_mape_pct"] > 0
    assert evaluation.feature_importances
    assert pytest.approx(sum(evaluation.feature_importances.values())) == 1.0
    assert evaluation.model is not None
    assert evaluation.residual_sigma > 0
    json.dumps(evaluation.to_dict(), allow_nan=False)


def test_reconstruction_bounds_and_position_sizing() -> None:
    forecast = reconstruct_prediction(
        0.01, 100.0, residual_sigma=0.02, vol_24h=0.01
    )
    assert forecast.pred_price_next == pytest.approx(100.0 * math.exp(0.01), rel=1e-15)
    assert forecast.pred_lower <= forecast.pred_price_next <= forecast.pred_upper
    assert forecast.position_side == "long"
    assert forecast.position_size == pytest.approx(1.0)

    flat = reconstruct_prediction(0.0001, 100.0, 0.01, 0.02)
    assert flat.position_side == "flat"
    assert flat.position_size == 0.0

    short = reconstruct_prediction(-0.005, 50.0, 0.01, 0.02)
    assert short.position_side == "short"
    assert short.position_size == pytest.approx(0.005 / 0.02)
    assert short.pred_lower <= short.pred_price_next <= short.pred_upper

    # Invalid volatility falls back to the floor rather than exploding a size.
    tiny_vol = reconstruct_prediction(0.004, 100.0, float("nan"), float("nan"))
    assert 0.0 <= tiny_vol.position_size <= 1.0
    assert tiny_vol.pred_lower < tiny_vol.pred_price_next < tiny_vol.pred_upper

    # Zero residual sigma is floored by realised volatility.
    floored = reconstruct_prediction(0.0, 100.0, 0.0, 0.01)
    assert floored.pred_lower < floored.pred_price_next < floored.pred_upper

    with pytest.raises(ValueError, match="current_price"):
        reconstruct_prediction(0.01, 0.0, 0.01, 0.01)
    with pytest.raises(ValueError, match="finite"):
        reconstruct_prediction(float("nan"), 100.0, 0.01, 0.01)


def _insert_hourly_bars(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    exchange: ExchangeCode,
    start: datetime,
    count: int,
    *,
    price: float = 100.0,
) -> list[datetime]:
    rows = []
    ends: list[datetime] = []
    for index in range(count):
        bar_start = start + timedelta(hours=index)
        bar_end = bar_start + timedelta(hours=1)
        close = price * math.exp(0.001 * index)
        rows.append(
            {
                "symbol": symbol,
                "exchange": exchange.value,
                "interval_minutes": 60,
                "bar_start_utc": bar_start,
                "bar_end_utc": bar_end,
                "open": close,
                "high": close * 1.002,
                "low": close * 0.998,
                "close": close,
                "volume": 1_000,
                "source": "test",
                "ingested_at": datetime.now(UTC),
            }
        )
        ends.append(bar_end)
    upsert_rows(conn, "ohlcv_bars", rows)
    return ends


def _prediction_row(
    *,
    symbol: str = "0700.HK",
    stage: str = "price_tech",
    version: str = "v1",
    prediction_id: str,
    as_of_close: datetime,
    target_open: datetime,
    target_close: datetime,
    current_price: float = 100.0,
    pred_log_return: float = 0.01,
    position_side: str = "long",
    position_size: float = 0.5,
) -> dict[str, object]:
    return {
        "prediction_id": prediction_id,
        "symbol": symbol,
        "exchange": "HKEX",
        "model_stage": stage,
        "model_version": version,
        "as_of_close_utc": as_of_close,
        "target_bar_open_utc": target_open,
        "target_bar_close_utc": target_close,
        "current_price": current_price,
        "pred_log_return": pred_log_return,
        "pred_price_next": current_price * math.exp(pred_log_return),
        "pred_lower": current_price * math.exp(pred_log_return - 0.02),
        "pred_upper": current_price * math.exp(pred_log_return + 0.02),
        "position_side": position_side,
        "position_size": position_size,
        "created_at": datetime.now(UTC),
    }


def test_verify_prediction_ledger_fills_once_and_leaves_future_rows_null(
    tmp_path: Path,
) -> None:
    conn = init_db(tmp_path / "ledger.duckdb")
    try:
        start = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
        ends = _insert_hourly_bars(conn, "0700.HK", ExchangeCode.HKEX, start, 4)
        verified_target = ends[1]
        future_target = start + timedelta(days=9)
        rows = [
            _prediction_row(
                prediction_id="pred-verified",
                as_of_close=start,
                target_open=start + timedelta(hours=1),
                target_close=verified_target,
                pred_log_return=0.02,
            ),
            _prediction_row(
                prediction_id="pred-future",
                as_of_close=start + timedelta(hours=1),
                target_open=verified_target,
                target_close=future_target,
            ),
        ]
        upsert_rows(conn, "prediction_ledger", rows)

        assert verify_prediction_ledger(conn) == 1
        filled = conn.execute(
            "SELECT actual_price_next, actual_log_return, verified_at "
            "FROM prediction_ledger WHERE prediction_id = 'pred-verified'"
        ).fetchone()
        actual = conn.execute(
            "SELECT close FROM ohlcv_bars WHERE symbol = ? AND interval_minutes = 60 "
            "AND bar_end_utc = ?",
            ["0700.HK", verified_target],
        ).fetchone()[0]
        assert filled[0] == pytest.approx(actual)
        assert filled[1] == pytest.approx(math.log(actual / 100.0))
        assert filled[2] is not None
        assert verify_prediction_ledger(conn) == 0

        pending = conn.execute(
            "SELECT verified_at, actual_price_next FROM prediction_ledger "
            "WHERE prediction_id = 'pred-future'"
        ).fetchone()
        assert pending == (None, None)
    finally:
        conn.close()


def test_prediction_ledger_check_constraints_are_enforced(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "constraints.duckdb")
    try:
        start = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
        with pytest.raises(duckdb.ConstraintException):
            upsert_rows(
                conn,
                "prediction_ledger",
                [
                    _prediction_row(
                        prediction_id="bad-side",
                        as_of_close=start,
                        target_open=start + timedelta(hours=1),
                        target_close=start + timedelta(hours=2),
                        position_side="up",
                    )
                ],
            )
        with pytest.raises(duckdb.ConstraintException):
            upsert_rows(
                conn,
                "prediction_ledger",
                [
                    _prediction_row(
                        prediction_id="bad-open",
                        as_of_close=start + timedelta(hours=1),
                        target_open=start,
                        target_close=start + timedelta(hours=1),
                    )
                ],
            )
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# End-to-end pipeline on a small offline universe
# --------------------------------------------------------------------------- #
HKEX_BUCKETS = ((9, 30), (10, 30), (11, 30), (13, 0), (13, 30), (14, 30), (15, 30))
KRX_BUCKETS = tuple((hour, 0) for hour in range(9, 15))
LOCAL_TZ = {
    ExchangeCode.HKEX: ZoneInfo("Asia/Hong_Kong"),
    ExchangeCode.KRX: ZoneInfo("Asia/Seoul"),
}
BUCKETS = {ExchangeCode.HKEX: HKEX_BUCKETS, ExchangeCode.KRX: KRX_BUCKETS}


def _trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _insert_market_history(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    exchange: ExchangeCode,
    start_date: date,
    days: int,
    *,
    price: float,
) -> list[datetime]:
    """Insert hourly + daily bars using the real session grid."""
    hourly: list[dict[str, object]] = []
    daily: list[dict[str, object]] = []
    index = 0
    for trading_date in _trading_days(start_date, days):
        closes: list[float] = []
        for hour, minute in BUCKETS[exchange]:
            span = bar_span_local(
                exchange,
                60,
                datetime.combine(
                    trading_date, time(hour, minute), tzinfo=LOCAL_TZ[exchange]
                ),
            )
            bar_start, bar_end = span.to_utc()
            close = price * math.exp(0.001 * index + 0.002 * math.sin(index / 3))
            hourly.append(
                {
                    "bar_start_utc": bar_start,
                    "bar_end_utc": bar_end,
                    "open": close * 0.999,
                    "high": close * 1.003,
                    "low": close * 0.997,
                    "close": close,
                    "volume": 1_000 + index,
                }
            )
            closes.append(close)
            index += 1
        day_close = closes[-1]
        span = bar_span_local(
            exchange, 1440, datetime.combine(trading_date, time(0, 0))
        )
        daily_start, daily_end = span.to_utc()
        daily.append(
            {
                "bar_start_utc": daily_start,
                "bar_end_utc": daily_end,
                "open": day_close * 0.998,
                "high": day_close * 1.005,
                "low": day_close * 0.994,
                "close": day_close,
                "volume": 20_000,
            }
        )
    ingested_at = datetime.now(UTC)
    for interval, bars in ((60, hourly), (1440, daily)):
        upsert_rows(
            conn,
            "ohlcv_bars",
            [
                {
                    "symbol": symbol,
                    "exchange": exchange.value,
                    "interval_minutes": interval,
                    "source": "test",
                    "ingested_at": ingested_at,
                    **bar,
                }
                for bar in bars
            ],
        )
    return [bar["bar_end_utc"] for bar in hourly]  # type: ignore[misc]


def _insert_signals(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    exchange: ExchangeCode,
    bar_ends: list[datetime],
    *,
    every: int = 3,
) -> None:
    rows = []
    for index, bar_end in enumerate(bar_ends[:-2]):
        if index % every:
            continue
        direction = "bullish" if index % 2 == 0 else "bearish"
        rows.append(
            {
                "signal_id": f"{symbol}-{index}",
                "source": "lihkg" if exchange is ExchangeCode.HKEX else "naver",
                "source_item_id": f"item-{symbol}-{index}",
                "symbol": symbol,
                "exchange": exchange.value,
                "sentiment_score": 0.6 if direction == "bullish" else -0.6,
                "direction": direction,
                "conviction": 0.7,
                "relevance_confidence": 0.9,
                "crowd_price_level": None,
                "is_sarcastic": False,
                "prompt_version": "v1",
                "published_at": bar_end - timedelta(minutes=15),
                "extracted_at": bar_end - timedelta(minutes=14),
            }
        )
    upsert_rows(conn, "extracted_signals", rows)


def test_pipeline_writes_40_style_ledger_rows_and_reconciles(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "pipeline.duckdb")
    try:
        history: dict[str, list[datetime]] = {}
        for symbol, exchange, price in (
            ("0700.HK", ExchangeCode.HKEX, 350.0),
            ("9988.HK", ExchangeCode.HKEX, 120.0),
            ("005930.KS", ExchangeCode.KRX, 70_000.0),
        ):
            ends = _insert_market_history(
                conn, symbol, exchange, date(2026, 11, 2), 9, price=price
            )
            _insert_signals(conn, symbol, exchange, ends)
            history[symbol] = ends

        hkex_ends = sorted(history["0700.HK"])
        cutoff = hkex_ends[len(hkex_ends) - 15]
        report_path = tmp_path / "ablation.json"
        report = run_training_and_predictions(
            conn,
            as_of_utc=cutoff,
            report_path=report_path,
            n_folds=2,
            symbols=tuple(history),
        )
        assert report.ledger_rows_written == len(history) * len(FEATURE_STAGES)
        assert report.sentiment_window_start_utc is not None
        rows = conn.execute(
            "SELECT symbol, model_stage, as_of_close_utc, target_bar_open_utc, "
            "target_bar_close_utc, current_price, pred_log_return, pred_price_next, "
            "pred_lower, pred_upper, position_side, position_size "
            "FROM prediction_ledger ORDER BY symbol, model_stage"
        ).fetchall()
        assert len(rows) == 12
        assert {row[1] for row in rows} == set(FEATURE_STAGES)
        for row in rows:
            _, _, as_of_close, target_open, target_close, price, pred, next_price, lower, upper, side, size = row
            assert target_open >= as_of_close
            assert target_close > target_open
            assert next_price == pytest.approx(price * math.exp(pred), rel=1e-12)
            assert lower <= next_price <= upper
            assert 0.0 <= size <= 1.0
            assert side in ("long", "short", "flat")

        payload = json.loads(report_path.read_text())
        assert set(payload["regimes"]) == {"full_history", "matched_sentiment"}
        assert set(payload["regimes"]["full_history"]) == {"price_tech", "sr_enhanced"}
        assert set(payload["regimes"]["matched_sentiment"]) == set(FEATURE_STAGES)
        assert payload["ledger"]["rows_written"] == 12
        for stage_payload in payload["regimes"]["matched_sentiment"].values():
            assert "feature_importances" in stage_payload
            assert "folds" in stage_payload

        # Target bars were stored after the cutoff, so every row reconciles.
        assert verify_prediction_ledger(conn) == 12
        assert verify_prediction_ledger(conn) == 0
        verified = conn.execute(
            "SELECT count(*) FROM prediction_ledger WHERE verified_at IS NOT NULL"
        ).fetchone()[0]
        assert verified == 12

        # A later cutoff has no next bar yet: its rows must stay unverified.
        later_cutoff = max(max(ends) for ends in history.values())
        second = run_training_and_predictions(
            conn,
            as_of_utc=later_cutoff,
            model_version="v2",
            report_path=None,
            n_folds=2,
            symbols=tuple(history),
        )
        assert second.ledger_rows_written == 12
        assert verify_prediction_ledger(conn) == 0
        pending = conn.execute(
            "SELECT count(*) FROM prediction_ledger "
            "WHERE verified_at IS NULL AND model_version = 'v2'"
        ).fetchone()[0]
        assert pending == 12
    finally:
        conn.close()


def test_pipeline_requires_signals_before_sentiment_stages(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "no-signals.duckdb")
    try:
        _insert_market_history(
            conn, "0700.HK", ExchangeCode.HKEX, date(2026, 11, 2), 3, price=350.0
        )
        with pytest.raises(ValueError, match="No extracted_signals"):
            run_training_and_predictions(
                conn,
                as_of_utc="2026-11-05T00:00:00Z",
                report_path=None,
                symbols=("0700.HK",),
            )
    finally:
        conn.close()


def test_walk_forward_handles_unsorted_frame_with_interior_nans() -> None:
    timestamps = pd.date_range("2026-09-01", periods=100, freq="h", tz="UTC")
    frame = synthetic_frame(timestamps, symbols=("0700.HK",))
    # Inject interior NaNs and shuffle rows so DataFrame.index != iloc offsets.
    frame.loc[[10, 25, 40], "target_log_return"] = float("nan")
    shuffled = frame.sample(frac=1.0, random_state=17).reset_index(drop=True)

    folds = make_walk_forward_folds(shuffled, n_folds=3)
    assert len(folds) == 3
    for fold in folds:
        train = shuffled.iloc[fold.train_idx]
        test = shuffled.iloc[fold.test_idx]
        assert train["target_log_return"].notna().all()
        assert (train["target_bar_close_utc"] <= pd.Timestamp(fold.train_cutoff_utc)).all()
        assert (test["as_of_close_utc"] >= pd.Timestamp(fold.test_start_utc)).all()


def test_pooled_sharpe_uses_empirical_bar_cadence() -> None:
    days = _trading_days(date(2026, 11, 2), 10)
    hk_rows: list[pd.DataFrame] = []
    kr_rows: list[pd.DataFrame] = []
    for offset, trading_day in enumerate(days):
        base = datetime.combine(trading_day, time(0, 0), tzinfo=UTC)
        hk_ts = pd.DatetimeIndex([base + timedelta(hours=h) for h in (2, 3, 6, 7)])
        kr_ts = pd.DatetimeIndex([base + timedelta(hours=h) for h in (1, 4, 5)])
        hk_rows.append(
            synthetic_frame(hk_ts, symbols=("0700.HK",), seed=10 + offset)
        )
        kr_rows.append(
            synthetic_frame(kr_ts, symbols=("005930.KS",), seed=100 + offset)
        )
    frame = pd.concat([*hk_rows, *kr_rows], ignore_index=True)
    evaluation = evaluate_stage(frame, "price_tech", n_folds=2, min_train_rows=10)
    pooled_ann = evaluation.metrics["pooled"]["annualization_factor"]
    hk_ann = evaluation.metrics["HKEX"]["annualization_factor"]
    kr_ann = evaluation.metrics["KRX"]["annualization_factor"]
    assert pooled_ann is not None and hk_ann is not None and kr_ann is not None
    # Pooled interleaves distinct HKEX + KRX hours (~7/day vs 4 HKEX and 3 KRX).
    assert pooled_ann == pytest.approx(math.sqrt(252.0 * 7.0), rel=1e-6)
    assert hk_ann == pytest.approx(math.sqrt(252.0 * 4.0), rel=1e-6)
    assert kr_ann == pytest.approx(math.sqrt(252.0 * 3.0), rel=1e-6)


def test_pipeline_rejects_stale_bars_when_target_already_opened(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "stale.duckdb")
    try:
        ends = _insert_market_history(
            conn, "0700.HK", ExchangeCode.HKEX, date(2026, 11, 2), 9, price=350.0
        )
        _insert_signals(conn, "0700.HK", ExchangeCode.HKEX, ends)
        stale_as_of = ends[-1] + timedelta(days=3)
        with pytest.raises(ValueError, match="already opened at"):
            run_training_and_predictions(
                conn,
                as_of_utc=stale_as_of,
                report_path=None,
                n_folds=2,
                symbols=("0700.HK",),
            )
        count = conn.execute("SELECT count(*) FROM prediction_ledger").fetchone()[0]
        assert count == 0
    finally:
        conn.close()


def test_metric_block_computes_exact_price_mape() -> None:
    empty = _metric_block(
        pd.DataFrame(columns=["symbol", "as_of_close_utc", "target_log_return", "prediction"]),
        cost_bps=10.0,
    )
    assert empty["price_mape_pct"] is None
    assert empty["zero_baseline_mape_pct"] is None

    spot = np.array([100.0, 200.0, 50.0])
    target_log_ret = np.array([math.log(1.10), math.log(0.80), math.log(1.05)])
    pred_log_ret = np.array([math.log(1.05), math.log(0.90), math.log(1.00)])
    rows = pd.DataFrame(
        {
            "symbol": ["0700.HK", "0700.HK", "005930.KS"],
            "as_of_close_utc": [
                datetime(2026, 12, 1, 2, 30, tzinfo=UTC),
                datetime(2026, 12, 2, 3, 30, tzinfo=UTC),
                datetime(2026, 12, 3, 4, 0, tzinfo=UTC),
            ],
            "target_log_return": target_log_ret,
            "prediction": pred_log_ret,
        }
    )
    metrics = _metric_block(rows, cost_bps=10.0)

    p_actual = spot * np.exp(target_log_ret)
    p_pred = spot * np.exp(pred_log_ret)
    expected_mape = float(np.mean(np.abs(p_pred - p_actual) / p_actual) * 100.0)
    expected_zero_mape = float(np.mean(np.abs(spot - p_actual) / p_actual) * 100.0)
    assert metrics["price_mape_pct"] == pytest.approx(
        float(np.mean(np.abs(np.expm1(pred_log_ret - target_log_ret))) * 100.0), rel=1e-12
    )
    assert metrics["price_mape_pct"] == pytest.approx(expected_mape, rel=1e-12)
    assert metrics["zero_baseline_mape_pct"] == pytest.approx(
        float(np.mean(np.abs(np.expm1(-target_log_ret))) * 100.0), rel=1e-12
    )
    assert metrics["zero_baseline_mape_pct"] == pytest.approx(expected_zero_mape, rel=1e-12)
