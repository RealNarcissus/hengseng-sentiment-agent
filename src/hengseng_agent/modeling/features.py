"""Causal cross-exchange feature matrix for next-bar log-return prediction.

One row is produced per closed ``1h`` bar of every tracked ticker. Row ``t`` may
only use information timestamped at or before ``bar_end_utc``:

* ``1h``/``1d`` bars are read with ``bar_end_utc <= as_of_utc`` and every
  derived series is backward-looking (shift/rolling/ewm/merge_asof only).
* Support/resistance is recomputed from the in-memory bar prefix via
  :func:`~hengseng_agent.analytics.support_resistance.compute_support_resistance_from_bars`,
  which filters ``bar_end_utc <= t`` itself.
* Signals are read with ``published_at <= as_of_utc`` and only the ones with
  ``relevance_confidence >= 0.5`` are aggregated; every window is ``(start, t]``.

The four ablation stages are cumulative: ``price_tech`` < ``sr_enhanced`` <
``sentiment`` < ``interaction``. The target is the log return of the *next*
closed bar on the exchange's own hourly grid, so overnight, lunch and weekend
gaps are never treated as one bar of return.

Feature names ending in ``h`` count stored hourly bars of that ticker, not wall
clock hours: reasonable for intraday horizons and identical across exchanges.
ATR-scaled features use the hourly Wilder ATR; the S/R engine's own ATR only
controls level tolerance. The crowd target is the most recent non-null
``crowd_price_level`` published in the last 72h.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

from ..analytics.support_resistance import compute_support_resistance_from_bars
from ..time_utils import ensure_utc, utc_now
from ..universe import ASSETS, ASSETS_BY_SYMBOL, ExchangeCode, get_exchange

FEATURE_STAGES: tuple[str, ...] = (
    "price_tech",
    "sr_enhanced",
    "sentiment",
    "interaction",
)

MIN_RELEVANCE_CONFIDENCE = 0.5
SENTIMENT_SOFT_CONVICTION = 0.1
DECAY_HALF_LIFE_HOURS = 12.0
DECAY_LOOKBACK_HOURS = 72
NEWS_SOURCES = frozenset({"exa"})
NEAR_LEVEL_ATR = 0.5
CROWD_TARGET_LOOKBACK_HOURS = 72

HOUR_INTERVAL_MINUTES = 60
DAY_INTERVAL_MINUTES = 1440

_PRICE_TECH_FEATURES: tuple[str, ...] = (
    "ret_1h",
    "ret_2h",
    "ret_4h",
    "ret_8h",
    "ret_24h",
    "vol_8h",
    "vol_24h",
    "atr_pct_14",
    "range_pct",
    "close_in_range",
    "ema_ratio_6_24",
    "rsi_14",
    "vol_z_24h",
    "daily_ret_1d",
    "daily_ret_5d",
    "daily_dist_20d_high",
    "daily_dist_20d_low",
    "is_hkex",
    "session_progress",
)

_SR_FEATURES: tuple[str, ...] = (
    "dist_sup_atr",
    "dist_sup_pct",
    "sup_strength",
    "sup_touches",
    "dist_res_atr",
    "dist_res_pct",
    "res_strength",
    "res_touches",
    "sr_channel_width_atr",
    "sr_channel_pos",
    "near_support",
    "near_resistance",
)

_SENTIMENT_FEATURES: tuple[str, ...] = (
    "bar_sent_mean",
    "bar_sent_count",
    "bar_bull_share",
    "bar_bear_share",
    "bar_sarcasm_share",
    "sent_4h",
    "sent_24h",
    "sent_72h",
    "exp_decay_sent_12h",
    "msg_count_24h",
    "attention_surge",
    "social_sent_48h",
    "news_sent_48h",
    "social_news_gap",
    "crowd_target_gap_pct",
    "has_crowd_target",
)

_INTERACTION_FEATURES: tuple[str, ...] = (
    "bullish_at_support",
    "bearish_at_resistance",
    "crowd_target_vs_resistance_atr",
    "crowd_target_vs_support_atr",
    "exchange_peer_sent_24h",
    "other_exchange_sent_24h",
)

FEATURE_COLUMNS: dict[str, tuple[str, ...]] = {
    "price_tech": _PRICE_TECH_FEATURES,
    "sr_enhanced": _PRICE_TECH_FEATURES + _SR_FEATURES,
    "sentiment": _PRICE_TECH_FEATURES + _SR_FEATURES + _SENTIMENT_FEATURES,
    "interaction": (
        _PRICE_TECH_FEATURES
        + _SR_FEATURES
        + _SENTIMENT_FEATURES
        + _INTERACTION_FEATURES
    ),
}

# Mirrors ``hengseng_agent.ingestion.market._HOURLY_SPANS`` exactly (a unit test
# keeps the two in sync) without importing yfinance from the modeling layer.
_HOURLY_SPANS: dict[ExchangeCode, dict[tuple[int, int], tuple[time, time]]] = {
    ExchangeCode.HKEX: {
        (9, 30): (time(9, 30), time(10, 30)),
        (10, 30): (time(10, 30), time(11, 30)),
        (11, 30): (time(11, 30), time(12, 0)),
        # Yahoo buckets the 13:00-13:30 afternoon open under 12:30; accept both.
        (12, 30): (time(13, 0), time(13, 30)),
        (13, 0): (time(13, 0), time(13, 30)),
        (13, 30): (time(13, 30), time(14, 30)),
        (14, 30): (time(14, 30), time(15, 30)),
        (15, 30): (time(15, 30), time(16, 10)),
    },
    ExchangeCode.KRX: {
        **{(hour, 0): (time(hour, 0), time(hour + 1, 0)) for hour in range(9, 15)},
        # The 15:00-15:30 KST tail is deliberately absent: market.py documents
        # that Yahoo's 1h feed never emits it, so it cannot be a target bar.
    },
}


def _local_span_order(exchange: ExchangeCode) -> tuple[tuple[int, int], ...]:
    """Distinct bar starts in local session order (HKEX 12:30/13:00 aliases)."""
    spans = _HOURLY_SPANS[exchange]
    ordered: list[tuple[int, int]] = []
    seen_ends: set[time] = set()
    for key in sorted(spans, key=lambda item: spans[item][0]):
        end = spans[key][1]
        if end in seen_ends:
            continue
        seen_ends.add(end)
        ordered.append(key)
    return tuple(ordered)


_SESSION_ORDER: dict[ExchangeCode, tuple[tuple[int, int], ...]] = {
    exchange: _local_span_order(exchange) for exchange in _HOURLY_SPANS
}


def next_target_bar_bounds(
    exchange: ExchangeCode | str, as_of_close_utc: datetime | str
) -> tuple[datetime, datetime]:
    """Return the next closed-bar window ``(open_utc, close_utc)`` after a close.

    Walks the exchange's exact hourly grid (the same buckets ``market.py``
    stores), skipping the lunch break, the overnight gap and weekends. Public
    holidays are not modelled here; missing market data remains the source of
    truth for which bars exist, exactly as in :mod:`hengseng_agent.calendar`.
    """
    spec = get_exchange(exchange)
    close = ensure_utc(as_of_close_utc)
    tz = ZoneInfo(spec.timezone)
    local_close = close.astimezone(tz)
    spans = _HOURLY_SPANS[spec.code]
    for day_offset in range(8):
        trading_date = (local_close + timedelta(days=day_offset)).date()
        if trading_date.weekday() >= 5:
            continue
        for key in _SESSION_ORDER[spec.code]:
            start_local = datetime.combine(trading_date, spans[key][0], tzinfo=tz)
            end_local = datetime.combine(trading_date, spans[key][1], tzinfo=tz)
            start_utc = start_local.astimezone(timezone.utc)
            if start_utc >= close:
                return start_utc, end_local.astimezone(timezone.utc)
    raise ValueError(
        f"{spec.code.value}: no hourly bar opens within 8 days of "
        f"{close.isoformat()}."
    )


def aligned_sentiment_window_start(
    min_published_at: datetime | str, bar_close_times: pd.Series | np.ndarray
) -> datetime:
    """First closed bar at or after the earliest signal, aligned to the grid.

    ``matched_sentiment`` may only start here: any earlier bar would be scored
    with zero sentiment purely because nothing had been scraped yet, which
    inflates sentiment-stage metrics.
    """
    earliest = ensure_utc(min_published_at)
    closes = pd.to_datetime(pd.Series(bar_close_times), utc=True)
    later = closes[closes >= earliest]
    if later.empty:
        raise ValueError(
            f"No hourly bar closes at or after the first signal "
            f"({earliest.isoformat()})."
        )
    return later.min().to_pydatetime()


@dataclass(frozen=True)
class _WindowStats:
    count: int
    weight: float
    weighted_sentiment: float
    bullish_weight: float
    bearish_weight: float
    sarcastic_weight: float
    crowd_price: float


@dataclass(frozen=True)
class _SymbolSignals:
    """Sorted signal arrays for one ticker, ready for windowed aggregation."""

    times_ns: np.ndarray
    weights: np.ndarray
    sentiment: np.ndarray
    bullish: np.ndarray
    bearish: np.ndarray
    sarcastic: np.ndarray
    crowd_prices: np.ndarray
    is_news: np.ndarray

    @classmethod
    def from_frame(cls, signals: pd.DataFrame) -> _SymbolSignals:
        if signals.empty:
            empty = np.empty(0, dtype=float)
            return cls(
                times_ns=np.empty(0, dtype="int64"),
                weights=empty,
                sentiment=empty,
                bullish=empty,
                bearish=empty,
                sarcastic=empty,
                crowd_prices=empty,
                is_news=empty,
            )
        ordered = signals.sort_values("published_at")
        conviction = ordered["conviction"].to_numpy(dtype=float)
        relevance = ordered["relevance_confidence"].to_numpy(dtype=float)
        direction = ordered["direction"].to_numpy()
        crowd = pd.to_numeric(
            ordered["crowd_price_level"], errors="coerce"
        ).to_numpy(dtype=float)
        return cls(
            times_ns=pd.to_datetime(ordered["published_at"], utc=True)
            .to_numpy(dtype="datetime64[ns]")
            .astype("int64"),
            weights=np.maximum(conviction, SENTIMENT_SOFT_CONVICTION) * relevance,
            sentiment=ordered["sentiment_score"].to_numpy(dtype=float),
            bullish=(direction == "bullish").astype(float),
            bearish=(direction == "bearish").astype(float),
            sarcastic=ordered["is_sarcastic"].astype(bool).to_numpy(dtype=float),
            crowd_prices=crowd,
            is_news=ordered["source"].isin(NEWS_SOURCES).to_numpy(dtype=float),
        )

    def _bounds(self, start: datetime, end: datetime) -> tuple[int, int]:
        start_ns = int(pd.Timestamp(ensure_utc(start)).value)
        end_ns = int(pd.Timestamp(ensure_utc(end)).value)
        return (
            int(np.searchsorted(self.times_ns, start_ns, side="right")),
            int(np.searchsorted(self.times_ns, end_ns, side="right")),
        )

    def window(
        self, start: datetime, end: datetime, *, news: bool | None = None
    ) -> _WindowStats:
        low, high = self._bounds(start, end)
        if high <= low:
            return _WindowStats(0, 0.0, math.nan, 0.0, 0.0, 0.0, math.nan)
        indices = slice(low, high)
        if news is not None:
            mask = self.is_news[indices] == (1.0 if news else 0.0)
            if not mask.any():
                return _WindowStats(0, 0.0, math.nan, 0.0, 0.0, 0.0, math.nan)
            weights = self.weights[indices][mask]
            sentiment = self.sentiment[indices][mask]
            bullish = self.bullish[indices][mask]
            bearish = self.bearish[indices][mask]
            sarcastic = self.sarcastic[indices][mask]
            crowd = self.crowd_prices[indices][mask]
        else:
            weights = self.weights[indices]
            sentiment = self.sentiment[indices]
            bullish = self.bullish[indices]
            bearish = self.bearish[indices]
            sarcastic = self.sarcastic[indices]
            crowd = self.crowd_prices[indices]
        total = float(weights.sum())
        finite_crowd = crowd[np.isfinite(crowd)]
        return _WindowStats(
            count=int(weights.size),
            weight=total,
            weighted_sentiment=(
                float(np.dot(weights, sentiment) / total) if total > 0 else math.nan
            ),
            bullish_weight=float(np.dot(weights, bullish)),
            bearish_weight=float(np.dot(weights, bearish)),
            sarcastic_weight=float(np.dot(weights, sarcastic)),
            crowd_price=float(finite_crowd[-1]) if finite_crowd.size else math.nan,
        )

    def decaying_sentiment(
        self, start: datetime, end: datetime, *, half_life_hours: float
    ) -> float:
        low, high = self._bounds(start, end)
        if high <= low:
            return math.nan
        end_ns = int(pd.Timestamp(ensure_utc(end)).value)
        ages_hours = (end_ns - self.times_ns[low:high]).astype(float) / 3.6e12
        combined = self.weights[low:high] * np.power(
            0.5, ages_hours / half_life_hours
        )
        total = float(combined.sum())
        if total <= 0:
            return math.nan
        return float(np.dot(combined, self.sentiment[low:high]) / total)


def _signal_book(signals: pd.DataFrame) -> dict[str, _SymbolSignals]:
    return {
        str(symbol): _SymbolSignals.from_frame(group)
        for symbol, group in signals.groupby("symbol", sort=False)
    }


def load_signals(
    conn: duckdb.DuckDBPyConnection,
    as_of_utc: datetime | str,
    *,
    symbols: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Load signals that are causal *and* confident enough for Stage 3."""
    as_of = ensure_utc(as_of_utc)
    where = ["published_at <= ?", "relevance_confidence >= ?"]
    params: list[object] = [as_of, MIN_RELEVANCE_CONFIDENCE]
    if symbols is not None:
        placeholders = ", ".join("?" for _ in symbols)
        where.append(f"symbol IN ({placeholders})")
        params.extend(symbols)
    frame = conn.execute(
        f"""
        SELECT symbol, exchange, source, sentiment_score, direction, conviction,
               relevance_confidence, crowd_price_level, is_sarcastic, published_at
        FROM extracted_signals
        WHERE {' AND '.join(where)}
        ORDER BY symbol, published_at
        """,
        params,
    ).fetchdf()
    if not frame.empty:
        frame["published_at"] = pd.to_datetime(frame["published_at"], utc=True)
        for column in (
            "sentiment_score",
            "conviction",
            "relevance_confidence",
            "crowd_price_level",
        ):
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(
                "float64"
            )
        frame["is_sarcastic"] = frame["is_sarcastic"].astype("boolean").fillna(False)
        frame["direction"] = frame["direction"].astype(str)
        frame["source"] = frame["source"].astype(str)
    return frame


def load_bars(
    conn: duckdb.DuckDBPyConnection,
    interval_minutes: int,
    as_of_utc: datetime | str,
    *,
    symbols: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Load closed bars per ticker, oldest first."""
    as_of = ensure_utc(as_of_utc)
    where = ["interval_minutes = ?", "bar_end_utc <= ?"]
    params: list[object] = [int(interval_minutes), as_of]
    if symbols is not None:
        placeholders = ", ".join("?" for _ in symbols)
        where.append(f"symbol IN ({placeholders})")
        params.extend(symbols)
    frame = conn.execute(
        f"""
        SELECT symbol, exchange, bar_start_utc, bar_end_utc,
               open, high, low, close, volume
        FROM ohlcv_bars
        WHERE {' AND '.join(where)}
        ORDER BY symbol, bar_start_utc
        """,
        params,
    ).fetchdf()
    if frame.empty:
        return frame
    for column in ("bar_start_utc", "bar_end_utc"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    return frame


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator != 0)


def _price_feature_frame(
    hourly: pd.DataFrame, daily: pd.DataFrame, exchange: ExchangeCode
) -> pd.DataFrame:
    frame = hourly.sort_values("bar_start_utc").reset_index(drop=True).copy()
    close = frame["close"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    volume = frame["volume"].astype(float)
    log_close = np.log(close)

    for horizon in (1, 2, 4, 8, 24):
        frame[f"ret_{horizon}h"] = log_close.diff(horizon)
    log_return = log_close.diff()
    frame["vol_8h"] = log_return.rolling(8, min_periods=4).std(ddof=1)
    frame["vol_24h"] = log_return.rolling(24, min_periods=8).std(ddof=1)

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_price = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    frame["atr_pct_14"] = _safe_ratio(atr_price, close)
    frame["_atr_price"] = atr_price

    frame["range_pct"] = _safe_ratio(high - low, close)
    span = high - low
    frame["close_in_range"] = np.where(
        span > 0, (close - low) / span.where(span > 0), 0.5
    )
    ema_fast = close.ewm(span=6, adjust=False, min_periods=12).mean()
    ema_slow = close.ewm(span=24, adjust=False, min_periods=24).mean()
    frame["ema_ratio_6_24"] = _safe_ratio(ema_fast, ema_slow)

    delta = close.diff()
    average_gain = (
        delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    )
    average_loss = (
        (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    )
    relative_strength = _safe_ratio(average_gain, average_loss)
    frame["rsi_14"] = np.select(
        [
            (average_loss == 0) & (average_gain > 0),
            (average_loss == 0) & (average_gain == 0),
        ],
        [100.0, 50.0],
        default=100.0 - 100.0 / (1.0 + relative_strength),
    )

    volume_mean = volume.rolling(24, min_periods=8).mean()
    volume_std = volume.rolling(24, min_periods=8).std(ddof=1)
    frame["vol_z_24h"] = _safe_ratio(volume - volume_mean, volume_std)

    # Daily context: only daily bars that have already closed at t are usable.
    if not daily.empty:
        daily_sorted = daily.sort_values("bar_end_utc").reset_index(drop=True)
        daily_close = daily_sorted["close"].astype(float)
        daily_context = pd.DataFrame(
            {
                "bar_end_utc": daily_sorted["bar_end_utc"],
                "daily_ret_1d": np.log(daily_close).diff(1),
                "daily_ret_5d": np.log(daily_close).diff(5),
                "daily_dist_20d_high": _safe_ratio(
                    daily_close,
                    daily_sorted["high"].astype(float).rolling(20, min_periods=5).max(),
                )
                - 1.0,
                "daily_dist_20d_low": _safe_ratio(
                    daily_close,
                    daily_sorted["low"].astype(float).rolling(20, min_periods=5).min(),
                )
                - 1.0,
            }
        )
        frame = pd.merge_asof(
            frame.sort_values("bar_end_utc"),
            daily_context,
            on="bar_end_utc",
            direction="backward",
            allow_exact_matches=True,
        )
    else:
        for column in (
            "daily_ret_1d",
            "daily_ret_5d",
            "daily_dist_20d_high",
            "daily_dist_20d_low",
        ):
            frame[column] = math.nan

    frame["is_hkex"] = 1.0 if exchange is ExchangeCode.HKEX else 0.0
    order = _SESSION_ORDER[exchange]
    spans = _HOURLY_SPANS[exchange]
    position_by_start: dict[tuple[int, int], int] = {}
    for position, key in enumerate(order):
        for alias, alias_span in spans.items():
            if alias_span == spans[key]:
                position_by_start[alias] = position
    local_start = frame["bar_start_utc"].dt.tz_convert(
        ZoneInfo(get_exchange(exchange).timezone)
    )
    keys = list(zip(local_start.dt.hour, local_start.dt.minute))
    try:
        indexes = np.array([position_by_start[key] for key in keys], dtype=float)
    except KeyError as exc:  # pragma: no cover - malformed bar guard
        raise ValueError(
            f"{exchange.value}: bar start {exc.args[0]} is outside the hourly "
            "session grid; refusing to guess session_progress."
        ) from exc
    frame["session_progress"] = (indexes + 1.0) / len(order)
    return frame


def _level_evidence(levels: tuple, nearest_price: float) -> tuple[float, int]:
    if not levels or not math.isfinite(nearest_price):
        return 0.0, 0
    closest = min(levels, key=lambda level: abs(level.price - nearest_price))
    return float(closest.strength), int(closest.touches)


def _sr_feature_row(
    symbol: str,
    hourly_prefix: pd.DataFrame,
    daily: pd.DataFrame,
    as_of: datetime,
    current_price: float,
    atr_price: float,
) -> dict[str, float]:
    summary = compute_support_resistance_from_bars(
        symbol, hourly_prefix, daily, as_of
    )
    support = (
        summary.nearest_support if summary.nearest_support is not None else math.nan
    )
    resistance = (
        summary.nearest_resistance
        if summary.nearest_resistance is not None
        else math.nan
    )
    support_strength, support_touches = _level_evidence(summary.supports, support)
    resistance_strength, resistance_touches = _level_evidence(
        summary.resistances, resistance
    )

    def atr_ratio(numerator: float) -> float:
        if (
            not math.isfinite(numerator)
            or not math.isfinite(atr_price)
            or atr_price <= 0
        ):
            return math.nan
        return numerator / atr_price

    dist_support = current_price - support
    dist_resistance = resistance - current_price
    dist_support_atr = atr_ratio(dist_support)
    dist_resistance_atr = atr_ratio(dist_resistance)
    channel = resistance - support
    return {
        "dist_sup_atr": dist_support_atr,
        "dist_sup_pct": dist_support / current_price * 100.0,
        "sup_strength": support_strength,
        "sup_touches": float(support_touches),
        "dist_res_atr": dist_resistance_atr,
        "dist_res_pct": dist_resistance / current_price * 100.0,
        "res_strength": resistance_strength,
        "res_touches": float(resistance_touches),
        "sr_channel_width_atr": atr_ratio(channel),
        "sr_channel_pos": (
            (current_price - support) / channel
            if math.isfinite(channel) and channel > 0
            else math.nan
        ),
        "near_support": (
            1.0
            if math.isfinite(dist_support_atr) and dist_support_atr <= NEAR_LEVEL_ATR
            else 0.0
        ),
        "near_resistance": (
            1.0
            if math.isfinite(dist_resistance_atr)
            and dist_resistance_atr <= NEAR_LEVEL_ATR
            else 0.0
        ),
        "_nearest_support": support,
        "_nearest_resistance": resistance,
    }


def _sentiment_feature_row(
    book: _SymbolSignals,
    previous_close: datetime,
    close: datetime,
    current_price: float,
) -> dict[str, float]:
    def hours_ago(hours: int) -> datetime:
        return close - timedelta(hours=hours)

    current_bar = book.window(previous_close, close)
    window_4h = book.window(hours_ago(4), close)
    window_24h = book.window(hours_ago(24), close)
    window_72h = book.window(hours_ago(72), close)
    social_48h = book.window(hours_ago(48), close, news=False)
    news_48h = book.window(hours_ago(48), close, news=True)

    def share(weight: float, total: float) -> float:
        return weight / total if total > 0 else math.nan

    gap = (
        social_48h.weighted_sentiment - news_48h.weighted_sentiment
        if math.isfinite(social_48h.weighted_sentiment)
        and math.isfinite(news_48h.weighted_sentiment)
        else math.nan
    )
    crowd_gap = (
        (window_72h.crowd_price / current_price - 1.0) * 100.0
        if math.isfinite(window_72h.crowd_price)
        else math.nan
    )
    prior_48h_count = max(0, window_72h.count - window_24h.count)
    attention_surge = (
        window_24h.count / max(1.0, prior_48h_count / 2.0)
        if window_72h.count > 0
        else 0.0
    )
    return {
        "bar_sent_mean": current_bar.weighted_sentiment,
        "bar_sent_count": float(current_bar.count),
        "bar_bull_share": share(current_bar.bullish_weight, current_bar.weight),
        "bar_bear_share": share(current_bar.bearish_weight, current_bar.weight),
        "bar_sarcasm_share": share(
            current_bar.sarcastic_weight, current_bar.weight
        ),
        "sent_4h": window_4h.weighted_sentiment,
        "sent_24h": window_24h.weighted_sentiment,
        "sent_72h": window_72h.weighted_sentiment,
        "exp_decay_sent_12h": book.decaying_sentiment(
            hours_ago(DECAY_LOOKBACK_HOURS),
            close,
            half_life_hours=DECAY_HALF_LIFE_HOURS,
        ),
        "msg_count_24h": float(window_24h.count),
        "attention_surge": attention_surge,
        "social_sent_48h": social_48h.weighted_sentiment,
        "news_sent_48h": news_48h.weighted_sentiment,
        "social_news_gap": gap,
        "crowd_target_gap_pct": crowd_gap,
        "has_crowd_target": 1.0 if math.isfinite(window_72h.crowd_price) else 0.0,
        "_crowd_target_price": window_72h.crowd_price,
    }


def _pair_sentiment(
    book: dict[str, _SymbolSignals],
    symbols: tuple[str, ...],
    start: datetime,
    end: datetime,
) -> float:
    """Weighted mean sentiment across ``symbols`` over ``(start, end]``."""
    total = 0.0
    weighted = 0.0
    for symbol in symbols:
        symbol_book = book.get(symbol)
        if symbol_book is None:
            continue
        stats = symbol_book.window(start, end)
        if stats.weight <= 0 or not math.isfinite(stats.weighted_sentiment):
            continue
        total += stats.weight
        weighted += stats.weight * stats.weighted_sentiment
    return weighted / total if total > 0 else math.nan


def _attach_targets(frame: pd.DataFrame, exchange: ExchangeCode) -> pd.DataFrame:
    bounds = [next_target_bar_bounds(exchange, close) for close in frame["bar_end_utc"]]
    frame["target_bar_open_utc"] = [item[0] for item in bounds]
    frame["target_bar_close_utc"] = [item[1] for item in bounds]
    next_start = frame["bar_start_utc"].shift(-1)
    next_end = frame["bar_end_utc"].shift(-1)
    next_close = frame["close"].shift(-1)
    aligned = (next_start == frame["target_bar_open_utc"]) & (
        next_end == frame["target_bar_close_utc"]
    )
    frame["target_log_return"] = np.where(
        aligned, np.log(next_close / frame["close"]), np.nan
    )
    return frame


def _build_symbol_frame(
    symbol: str,
    hourly: pd.DataFrame,
    daily: pd.DataFrame,
    book: _SymbolSignals,
) -> pd.DataFrame:
    asset = ASSETS_BY_SYMBOL[symbol]
    price = _price_feature_frame(hourly, daily, asset.exchange)
    price = _attach_targets(price, asset.exchange)
    atr_price = price["_atr_price"]

    sr_rows: list[dict[str, float]] = []
    for index, row in price.iterrows():
        close_ts = row["bar_end_utc"].to_pydatetime()
        sr_rows.append(
            _sr_feature_row(
                symbol,
                hourly[hourly["bar_end_utc"] <= row["bar_end_utc"]],
                daily,
                close_ts,
                float(row["close"]),
                float(atr_price.iloc[index]),
            )
        )
    sr_frame = pd.DataFrame(sr_rows, index=price.index)

    previous_closes = price["bar_end_utc"].shift(1)
    sentiment_rows: list[dict[str, float]] = []
    for index, row in price.iterrows():
        previous = previous_closes.iloc[index]
        if pd.isna(previous):
            previous = row["bar_end_utc"] - pd.Timedelta(hours=1)
        sentiment_rows.append(
            _sentiment_feature_row(
                book,
                previous.to_pydatetime(),
                row["bar_end_utc"].to_pydatetime(),
                float(row["close"]),
            )
        )
    sentiment_frame = pd.DataFrame(sentiment_rows, index=price.index)

    base = pd.concat([price, sr_frame, sentiment_frame], axis=1)
    base["symbol"] = symbol
    base["exchange"] = asset.exchange.value
    base["as_of_close_utc"] = base["bar_end_utc"]
    base["current_price"] = base["close"].astype(float)
    return base


def build_feature_matrix(
    conn: duckdb.DuckDBPyConnection,
    *,
    as_of_utc: datetime | str | None = None,
    symbols: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Build the causal feature matrix for every ticker up to ``as_of_utc``."""
    as_of = ensure_utc(as_of_utc) if as_of_utc is not None else utc_now()
    selected = symbols if symbols is not None else tuple(asset.symbol for asset in ASSETS)
    unknown = [symbol for symbol in selected if symbol not in ASSETS_BY_SYMBOL]
    if unknown:
        raise ValueError(f"Unknown ticker(s) {unknown}; not in the HengSeng universe.")
    hourly = load_bars(conn, HOUR_INTERVAL_MINUTES, as_of, symbols=selected)
    daily = load_bars(conn, DAY_INTERVAL_MINUTES, as_of, symbols=selected)
    if hourly.empty:
        raise ValueError(
            f"No closed 60m bars at or before {as_of.isoformat()}; cannot build features."
        )
    signals = load_signals(conn, as_of, symbols=selected)
    book = _signal_book(signals)
    empty_book = _SymbolSignals.from_frame(signals.iloc[0:0])

    frames: list[pd.DataFrame] = []
    for symbol in selected:
        symbol_hourly = hourly[hourly["symbol"] == symbol]
        if symbol_hourly.empty:
            raise ValueError(
                f"{symbol}: no closed 60m bars at or before {as_of.isoformat()}."
            )
        frames.append(
            _build_symbol_frame(
                symbol,
                symbol_hourly,
                daily[daily["symbol"] == symbol],
                book.get(symbol, empty_book),
            )
        )
    combined = pd.concat(frames, ignore_index=True)
    combined = _attach_interactions(combined, book, selected)
    combined = combined.sort_values(
        ["as_of_close_utc", "symbol"], kind="mergesort"
    ).reset_index(drop=True)
    return combined.drop(
        columns=[column for column in combined.columns if column.startswith("_")]
    )


def _attach_interactions(
    frame: pd.DataFrame,
    book: dict[str, _SymbolSignals],
    selected: tuple[str, ...],
) -> pd.DataFrame:
    by_exchange: dict[str, tuple[str, ...]] = {
        exchange.value: tuple(
            symbol
            for symbol in selected
            if ASSETS_BY_SYMBOL[symbol].exchange is exchange
        )
        for exchange in (ExchangeCode.HKEX, ExchangeCode.KRX)
    }

    peer: list[float] = []
    other: list[float] = []
    for row in frame.itertuples(index=False):
        close = row.bar_end_utc.to_pydatetime()
        start = close - timedelta(hours=24)
        same_exchange = by_exchange[row.exchange]
        opposite = (
            ExchangeCode.KRX
            if row.exchange == ExchangeCode.HKEX.value
            else ExchangeCode.HKEX
        )
        peers = tuple(symbol for symbol in same_exchange if symbol != row.symbol)
        peer.append(_pair_sentiment(book, peers, start, close))
        other.append(
            _pair_sentiment(book, by_exchange[opposite.value], start, close)
        )

    frame = frame.copy()
    frame["exchange_peer_sent_24h"] = peer
    frame["other_exchange_sent_24h"] = other

    sentiment = frame["sent_24h"].fillna(0.0)
    frame["bullish_at_support"] = frame["near_support"] * sentiment.clip(lower=0.0)
    frame["bearish_at_resistance"] = frame["near_resistance"] * (
        -sentiment.clip(upper=0.0)
    )
    atr_price = frame["_atr_price"]
    frame["crowd_target_vs_resistance_atr"] = (
        frame["_crowd_target_price"] - frame["_nearest_resistance"]
    ) / atr_price.where(atr_price > 0)
    frame["crowd_target_vs_support_atr"] = (
        frame["_crowd_target_price"] - frame["_nearest_support"]
    ) / atr_price.where(atr_price > 0)
    return frame


def feature_columns(stage: str) -> tuple[str, ...]:
    try:
        return FEATURE_COLUMNS[stage]
    except KeyError as exc:
        raise ValueError(
            f"Unknown stage {stage!r}; expected one of {FEATURE_STAGES}."
        ) from exc
