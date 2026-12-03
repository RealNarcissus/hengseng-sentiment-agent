"""Purged walk-forward evaluation, prediction reconstruction and position sizing.

The evaluation design has two clean regimes:

* ``full_history`` scores ``price_tech`` and ``sr_enhanced`` over every closed
  hourly bar, because neither needs social data.
* ``matched_sentiment`` scores all four stages on the *same* bars, starting at
  the first bar that closes after the earliest extracted signal. Comparing a
  sentiment model with pre-scrape bars would hand it a fake edge: those bars
  carry zeros only because no post had been collected yet.

Every fold is an expanding window. Training observations must satisfy
``target_bar_close_utc <= test_start_utc - timedelta(minutes=bar_minutes * (purge_bars + embargo_bars))``
(a wall-clock purge + embargo gap); the splitter asserts that no training
target reaches the test window, so a target spanning the boundary can never
leak. Scaling/imputation, when used at all, is fit inside the fold only;
LightGBM consumes ``NaN`` natively and needs neither.

Returns are predicted, never prices: ``pred_price_next`` is reconstructed as
``current_price * exp(pred_log_return)`` and the interval around it uses the
walk-forward residual sigma, floored by realised volatility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .features import FEATURE_COLUMNS, feature_columns

RANDOM_STATE = 42
N_FOLDS = 4
PURGE_BARS = 1
EMBARGO_BARS = 1
BAR_MINUTES = 60
MIN_TRAIN_ROWS = 40
DEFAULT_COST_BPS = 12.0
DEADBAND = 0.0005
Z_80 = 1.28155
RESIDUAL_SIGMA_VOL_FLOOR = 0.25
MIN_VOL_FLOOR = 0.005

# ``reg_alpha``/``reg_lambda`` are not scale-free: LightGBM's L1 penalty zeroes
# a leaf when |sum(gradient)| <= alpha, and decimal log returns (~0.015) with
# ~600 rows sum below alpha=1.0, collapsing every tree to a constant. Scaling
# targets into basis points raises gradient sums into the hundreds so splits
# fire cleanly (effectively slackening L1 at that scale); predictions are
# divided back to decimal log returns.
TARGET_SCALE_BPS = 10_000.0

# Fallback bar cadence when fewer than two distinct trading dates are present.
DEFAULT_BARS_PER_DAY = 6.5
TRADING_DAYS_PER_YEAR = 252.0


@dataclass(frozen=True)
class WalkForwardFold:
    """One expanding-window test block plus its purged/embargoed training set."""

    index: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_start_utc: datetime
    test_end_utc: datetime | None
    train_cutoff_utc: datetime


@dataclass(frozen=True)
class Forecast:
    """A reconstructed next-bar forecast with its position sizing."""

    pred_log_return: float
    pred_price_next: float
    pred_lower: float
    pred_upper: float
    position_side: str
    position_size: float


@dataclass(frozen=True)
class StageEvaluation:
    """Metrics and the final fitted model for one ablation stage."""

    stage: str
    features: tuple[str, ...]
    metrics: dict[str, dict[str, float | None]]
    feature_importances: dict[str, float]
    folds: tuple[dict[str, object], ...]
    n_rows: int
    n_timestamps: int
    skipped_folds: int
    residual_sigma: float
    training_rows: int
    model: lgb.LGBMRegressor | None = field(default=None, repr=False)
    prediction_frame: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "features": list(self.features),
            "training_rows": self.training_rows,
            "evaluated_rows": self.n_rows,
            "evaluated_timestamps": self.n_timestamps,
            "skipped_folds": self.skipped_folds,
            "folds": list(self.folds),
            "residual_sigma": self.residual_sigma,
            "metrics": self.metrics,
            "feature_importances": self.feature_importances,
        }


def _model_params(min_child_samples: int) -> dict[str, object]:
    return {
        "objective": "regression",
        "random_state": RANDOM_STATE,
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": min_child_samples,
        "learning_rate": 0.05,
        "n_estimators": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
    }


def _fit_model(
    features: pd.DataFrame, target: np.ndarray, *, rows: int | None = None
) -> lgb.LGBMRegressor:
    count = int(rows if rows is not None else len(target))
    # LightGBM rejects min_child_samples > n; shrink only for tiny folds.
    min_child_samples = 20 if count >= 40 else max(2, count // 4)
    model = lgb.LGBMRegressor(**_model_params(min_child_samples))
    model.fit(features, target * TARGET_SCALE_BPS)
    return model


def make_walk_forward_folds(
    frame: pd.DataFrame,
    *,
    n_folds: int = N_FOLDS,
    purge_bars: int = PURGE_BARS,
    embargo_bars: int = EMBARGO_BARS,
    bar_minutes: int = BAR_MINUTES,
    min_train_rows: int = MIN_TRAIN_ROWS,
) -> tuple[WalkForwardFold, ...]:
    """Build expanding-window folds over chronological timestamps.

    All tickers sharing an ``as_of_close_utc`` land in the same test block, so
    the cross-section is never split. Folds whose training block is smaller than
    ``min_train_rows`` are still returned but reported as skipped by
    :func:`evaluate_stage`; the leak assertions run for every fold regardless.
    """
    if purge_bars < 1 or embargo_bars < 1:
        raise ValueError("purge_bars and embargo_bars must both be at least 1.")
    if n_folds < 1:
        raise ValueError(f"n_folds must be positive, got {n_folds}.")
    if bar_minutes <= 0:
        raise ValueError(f"bar_minutes must be positive, got {bar_minutes}.")

    data = frame.reset_index(drop=True)
    target = pd.to_numeric(data["target_log_return"], errors="coerce")
    # Keep the original positional index: folds return positions into ``frame``.
    ordered = data.loc[target.notna()].sort_values(
        ["as_of_close_utc", "symbol"], kind="mergesort"
    )
    if ordered.empty:
        return ()
    times = ordered["as_of_close_utc"].drop_duplicates().sort_values(
        kind="mergesort"
    ).reset_index(drop=True)
    if len(times) < 2:
        return ()

    gap = timedelta(minutes=bar_minutes * (purge_bars + embargo_bars))
    initial = max(1, len(times) // 2)
    remaining = len(times) - initial
    fold_size = max(1, remaining // n_folds) if remaining > 0 else 0
    folds: list[WalkForwardFold] = []
    for index in range(n_folds):
        start_position = initial + index * fold_size
        if start_position >= len(times):
            break
        end_position = min(start_position + fold_size, len(times))
        is_last = index == n_folds - 1
        test_start = times.iloc[start_position].to_pydatetime()
        test_end = (
            None
            if is_last or end_position >= len(times)
            else times.iloc[end_position].to_pydatetime()
        )
        train_cutoff = test_start - gap
        train_mask = ordered["target_bar_close_utc"] <= train_cutoff
        test_mask = ordered["as_of_close_utc"] >= test_start
        if test_end is not None:
            test_mask &= ordered["as_of_close_utc"] < test_end
        train_idx = ordered.index[train_mask.to_numpy()].to_numpy(dtype=int)
        test_idx = ordered.index[test_mask.to_numpy()].to_numpy(dtype=int)
        if test_idx.size == 0:
            continue
        if train_idx.size:
            latest_target = ordered.loc[train_idx, "target_bar_close_utc"].max()
            if latest_target >= test_start or latest_target > train_cutoff:
                raise RuntimeError(
                    "Leakage in walk-forward split: training target "
                    f"{latest_target.isoformat()} reaches test start "
                    f"{test_start.isoformat()} (cutoff "
                    f"{train_cutoff.isoformat()})."
                )
        folds.append(
            WalkForwardFold(
                index=index,
                train_idx=train_idx,
                test_idx=test_idx,
                test_start_utc=test_start,
                test_end_utc=test_end,
                train_cutoff_utc=train_cutoff,
            )
        )
    return tuple(folds)


def _finite(value: float) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _annualization_factor(timestamps: pd.DatetimeIndex) -> float:
    """Empirical sqrt(periods/year) matching each series' bar cadence.

    Pooled multi-exchange series interleave HKEX and KRX closes (~11-12
    timestamps/day) whereas single-exchange series have ~6-7/day. Scaling by the
    observed periods-per-trading-day * 252 keeps pooled and single-exchange
    Sharpe ratios time-consistent.
    """
    n_periods = len(timestamps)
    n_days = int(timestamps.normalize().nunique()) if n_periods else 0
    if n_days >= 2:
        bars_per_day = n_periods / n_days
    else:
        bars_per_day = DEFAULT_BARS_PER_DAY
    return math.sqrt(TRADING_DAYS_PER_YEAR * bars_per_day)


def _sharpe(values: np.ndarray, annualization_factor: float) -> float | None:
    if values.size < 2:
        return None
    deviation = float(np.std(values, ddof=1))
    if deviation <= 0 or not math.isfinite(deviation):
        return None
    return float(np.mean(values) / deviation * annualization_factor)


def _metric_block(rows: pd.DataFrame, *, cost_bps: float) -> dict[str, float | None]:
    """All metrics for one pooled or per-exchange slice of test rows."""
    if rows.empty:
        return {
            "n_rows": 0,
            "n_timestamps": 0,
            "annualization_factor": None,
            "rmse": None,
            "mae": None,
            "zero_baseline_rmse": None,
            "zero_baseline_mae": None,
            "price_mape_pct": None,
            "zero_baseline_mape_pct": None,
            "directional_accuracy": None,
            "spearman_ic": None,
            "spearman_pvalue": None,
            "gross_sharpe": None,
            "net_sharpe": None,
            "hit_rate": None,
            "max_drawdown": None,
            "avg_turnover": None,
            "total_gross_return": None,
            "total_net_return": None,
        }
    target = rows["target_log_return"].to_numpy(dtype=float)
    prediction = rows["prediction"].to_numpy(dtype=float)
    residual = target - prediction
    zero_rmse = float(np.sqrt(np.mean(np.square(target))))

    ordered = rows.sort_values(["symbol", "as_of_close_utc"], kind="mergesort")
    side = np.where(
        ordered["prediction"].to_numpy(dtype=float) > DEADBAND,
        1.0,
        np.where(
            ordered["prediction"].to_numpy(dtype=float) < -DEADBAND, -1.0, 0.0
        ),
    )
    previous_side = (
        pd.Series(side)
        .groupby(ordered["symbol"].to_numpy())
        .shift(1)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    turnover = np.abs(side - previous_side)
    realised_simple = np.expm1(ordered["target_log_return"].to_numpy(dtype=float))
    gross = side * realised_simple
    net = gross - turnover * cost_bps / 10_000.0
    aggregate = (
        pd.DataFrame(
            {"as_of_close_utc": ordered["as_of_close_utc"].to_numpy(), "net": net}
        )
        .groupby("as_of_close_utc")["net"]
        .mean()
        .sort_index()
    )
    annualization_factor = _annualization_factor(pd.DatetimeIndex(aggregate.index))
    net_series = aggregate.to_numpy(dtype=float)
    equity = np.cumprod(1.0 + net_series) if net_series.size else np.array([])
    drawdown = (
        float(np.min(equity / np.maximum.accumulate(equity) - 1.0))
        if equity.size
        else None
    )

    nonzero = (prediction != 0) & (target != 0)
    directional = (
        float(np.mean(np.sign(prediction[nonzero]) == np.sign(target[nonzero])))
        if np.any(nonzero)
        else None
    )
    traded = side != 0
    hit_rate = float(np.mean(gross[traded] > 0)) if np.any(traded) else None
    if prediction.size > 2 and np.std(prediction) > 0 and np.std(target) > 0:
        ic, pvalue = spearmanr(prediction, target)
        spearman_ic, spearman_pvalue = _finite(ic), _finite(pvalue)
    else:
        spearman_ic, spearman_pvalue = None, None

    gross_series = _aggregate_by_time(ordered, gross)
    price_mape_pct = float(np.mean(np.abs(np.expm1(prediction - target))) * 100.0)
    zero_baseline_mape_pct = float(np.mean(np.abs(np.expm1(-target))) * 100.0)
    return {
        "n_rows": int(len(rows)),
        "n_timestamps": int(aggregate.size),
        "annualization_factor": _finite(annualization_factor),
        "rmse": _finite(float(np.sqrt(np.mean(np.square(residual))))),
        "mae": _finite(float(np.mean(np.abs(residual)))),
        "zero_baseline_rmse": _finite(zero_rmse),
        "zero_baseline_mae": _finite(float(np.mean(np.abs(target)))),
        "price_mape_pct": _finite(price_mape_pct),
        "zero_baseline_mape_pct": _finite(zero_baseline_mape_pct),
        "directional_accuracy": directional,
        "spearman_ic": spearman_ic,
        "spearman_pvalue": spearman_pvalue,
        "gross_sharpe": _sharpe(gross_series, annualization_factor),
        "net_sharpe": _sharpe(net_series, annualization_factor),
        "hit_rate": hit_rate,
        "max_drawdown": drawdown,
        "avg_turnover": _finite(float(np.mean(turnover))),
        "total_gross_return": _total_return(gross_series),
        "total_net_return": _total_return(net_series),
    }


def _aggregate_by_time(ordered: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    return (
        pd.DataFrame(
            {"as_of_close_utc": ordered["as_of_close_utc"].to_numpy(), "value": values}
        )
        .groupby("as_of_close_utc")["value"]
        .mean()
        .sort_index()
        .to_numpy(dtype=float)
    )


def _total_return(values: np.ndarray) -> float | None:
    if not values.size:
        return None
    return _finite(float(np.cumprod(1.0 + values)[-1] - 1.0))


def evaluate_stage(
    frame: pd.DataFrame,
    stage: str,
    *,
    cost_bps: float = DEFAULT_COST_BPS,
    n_folds: int = N_FOLDS,
    min_train_rows: int = MIN_TRAIN_ROWS,
) -> StageEvaluation:
    """Walk-forward-evaluate ``stage`` and fit its final model on all history.

    The final model is fitted on every row whose target is already realized
    (``target_log_return`` not NaN) inside ``frame``; the pipeline passes only
    bars with ``target_bar_close_utc <= as_of`` there.
    """
    features = feature_columns(stage)
    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise ValueError(f"Stage {stage!r}: frame is missing feature column(s) {missing}.")
    if cost_bps < 0:
        raise ValueError(f"cost_bps must be non-negative, got {cost_bps}.")

    folds = make_walk_forward_folds(
        frame, n_folds=n_folds, min_train_rows=min_train_rows
    )
    prediction_frames: list[pd.DataFrame] = []
    fold_records: list[dict[str, object]] = []
    skipped = 0
    for fold in folds:
        train_rows = frame.iloc[fold.train_idx]
        test_rows = frame.iloc[fold.test_idx]
        record: dict[str, object] = {
            "fold": fold.index,
            "train_rows": int(len(train_rows)),
            "test_rows": int(len(test_rows)),
            "test_start_utc": fold.test_start_utc.isoformat(),
            "test_end_utc": (
                fold.test_end_utc.isoformat() if fold.test_end_utc else None
            ),
            "train_cutoff_utc": fold.train_cutoff_utc.isoformat(),
        }
        if len(train_rows) < min_train_rows:
            skipped += 1
            record["skipped"] = "train_rows_below_minimum"
            fold_records.append(record)
            continue
        model = _fit_model(
            train_rows.loc[:, features],
            train_rows["target_log_return"].to_numpy(dtype=float),
            rows=len(train_rows),
        )
        prediction = model.predict(test_rows.loc[:, features]) / TARGET_SCALE_BPS
        prediction_frames.append(
            test_rows.loc[
                :,
                [
                    "symbol",
                    "exchange",
                    "as_of_close_utc",
                    "target_log_return",
                ],
            ].assign(prediction=prediction)
        )
        record["skipped"] = None
        fold_records.append(record)

    if prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True)
        metrics = {
            "pooled": _metric_block(predictions, cost_bps=cost_bps),
            **{
                exchange: _metric_block(
                    predictions[predictions["exchange"] == exchange],
                    cost_bps=cost_bps,
                )
                for exchange in ("HKEX", "KRX")
            },
        }
        residuals = (
            predictions["target_log_return"].to_numpy(dtype=float)
            - predictions["prediction"].to_numpy(dtype=float)
        )
        residual_sigma = (
            float(np.std(residuals, ddof=1)) if residuals.size > 1 else 0.0
        )
    else:
        predictions = pd.DataFrame(
            columns=["symbol", "exchange", "as_of_close_utc", "target_log_return"]
        )
        empty = _metric_block(
            pd.DataFrame(
                {
                    "symbol": [],
                    "exchange": [],
                    "as_of_close_utc": pd.Series([], dtype="datetime64[ns, UTC]"),
                    "target_log_return": [],
                    "prediction": [],
                }
            ),
            cost_bps=cost_bps,
        )
        metrics = {"pooled": empty, "HKEX": empty, "KRX": empty}
        residual_sigma = 0.0

    evaluable = frame.loc[
        pd.to_numeric(frame["target_log_return"], errors="coerce").notna()
    ]
    if len(evaluable) >= min_train_rows:
        final_model = _fit_model(
            evaluable.loc[:, features],
            evaluable["target_log_return"].to_numpy(dtype=float),
            rows=len(evaluable),
        )
        gains = final_model.booster_.feature_importance(importance_type="gain")
        total_gain = float(np.sum(gains))
        importances = {
            name: (float(gain) / total_gain if total_gain > 0 else 0.0)
            for name, gain in zip(features, gains)
        }
    else:
        final_model = None
        importances = {}

    return StageEvaluation(
        stage=stage,
        features=features,
        metrics=metrics,
        feature_importances=importances,
        folds=tuple(fold_records),
        n_rows=int(len(predictions)),
        n_timestamps=int(
            predictions["as_of_close_utc"].nunique() if len(predictions) else 0
        ),
        skipped_folds=skipped,
        residual_sigma=residual_sigma,
        training_rows=int(len(evaluable)),
        model=final_model,
        prediction_frame=predictions,
    )


def predict_stage(evaluation: StageEvaluation, rows: pd.DataFrame) -> np.ndarray:
    """Predict with the evaluation's final model; fail loudly when absent."""
    if evaluation.model is None:
        raise ValueError(
            f"Stage {evaluation.stage!r} has no fitted model "
            f"({evaluation.training_rows} training rows)."
        )
    missing = [column for column in evaluation.features if column not in rows.columns]
    if missing:
        raise ValueError(
            f"Stage {evaluation.stage!r}: prediction rows miss {missing}."
        )
    return (
        np.asarray(
            evaluation.model.predict(rows.loc[:, evaluation.features]), dtype=float
        )
        / TARGET_SCALE_BPS
    )


def reconstruct_prediction(
    pred_log_return: float,
    current_price: float,
    residual_sigma: float,
    vol_24h: float,
    *,
    deadband: float = DEADBAND,
) -> Forecast:
    """Reconstruct ``P_{t+1}`` and size the position.

    ``residual_sigma`` comes from walk-forward residuals and is floored at
    ``RESIDUAL_SIGMA_VOL_FLOOR * vol_24h`` so a suspiciously small in-sample
    residual cannot produce a near-zero interval. The interval is strictly
    monotone around ``pred_price_next``, which guarantees the ledger's
    ``pred_lower <= pred_price_next <= pred_upper`` invariant.
    """
    prediction = float(pred_log_return)
    price = float(current_price)
    if not math.isfinite(prediction):
        raise ValueError(f"pred_log_return must be finite, got {pred_log_return!r}.")
    if not math.isfinite(price) or price <= 0:
        raise ValueError(f"current_price must be positive, got {current_price!r}.")
    volatility = (
        float(vol_24h)
        if vol_24h is not None and math.isfinite(float(vol_24h)) and float(vol_24h) > 0
        else MIN_VOL_FLOOR
    )
    sigma = max(
        float(residual_sigma)
        if residual_sigma is not None and math.isfinite(float(residual_sigma))
        else 0.0,
        RESIDUAL_SIGMA_VOL_FLOOR * volatility,
    )
    if sigma <= 0:
        raise ValueError("residual_sigma collapsed to zero; cannot bound the forecast.")

    pred_price_next = price * math.exp(prediction)
    pred_lower = price * math.exp(prediction - Z_80 * sigma)
    pred_upper = price * math.exp(prediction + Z_80 * sigma)
    if not pred_lower <= pred_price_next <= pred_upper:
        raise AssertionError("Prediction interval does not contain the point forecast.")

    if abs(prediction) <= deadband:
        side, size = "flat", 0.0
    else:
        side = "long" if prediction > 0 else "short"
        size = min(1.0, abs(prediction) / max(volatility, MIN_VOL_FLOOR))
    return Forecast(
        pred_log_return=prediction,
        pred_price_next=pred_price_next,
        pred_lower=pred_lower,
        pred_upper=pred_upper,
        position_side=side,
        position_size=size,
    )


__all__ = [
    "DEFAULT_COST_BPS",
    "DEADBAND",
    "Forecast",
    "StageEvaluation",
    "WalkForwardFold",
    "evaluate_stage",
    "make_walk_forward_folds",
    "predict_stage",
    "reconstruct_prediction",
    "FEATURE_COLUMNS",
]
