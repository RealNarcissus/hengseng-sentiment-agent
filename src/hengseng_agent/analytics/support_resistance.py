"""Causal multi-method support and resistance levels.

Three complementary methods are combined:

1. Clustered swing-pivot fractals on ``1d`` and ``1h`` bars.
2. A volume-by-price profile whose prominent high-volume nodes (HVNs) are
   detected with :func:`scipy.signal.find_peaks`.
3. Psychological round numbers whose step adapts to the price magnitude
   (a HKD 350 stock and a KRW 1,290,000 stock are not on the same grid).

Every read is bounded by ``bar_end_utc <= as_of_utc`` and every fractal is
additionally gated on its right-hand confirmation bar having closed, so adding
future bars can never change a historical result.

Level ``strength`` is always in ``[0, 1]`` and already includes a per-method
reliability weight; ``touches`` counts historical interactions with the level.
Ranking within a side blends that strength with proximity, so the persisted set
stays actionable rather than merely historical.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import duckdb
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ..storage.writers import upsert_rows
from ..time_utils import ensure_utc, utc_now
from ..universe import ASSETS_BY_SYMBOL

LevelType = Literal["support", "resistance"]
Method = Literal["fractal", "volume_profile", "round_number"]

HOUR_INTERVAL_MINUTES = 60
DAY_INTERVAL_MINUTES = 1440
ATR_PERIOD = 14
DEFAULT_REFERENCE_INTERVAL_MINUTES = HOUR_INTERVAL_MINUTES

# Fractal geometry and reliability per timeframe. Daily pivots are stronger
# evidence than hourly pivots, so they carry a larger weight in the cluster.
_FRACTAL_SETTINGS: tuple[tuple[str, int, int, float], ...] = (
    ("1d", 2, 2, 1.0),
    ("1h", 3, 3, 0.6),
)
_METHOD_WEIGHTS: dict[str, float] = {
    "fractal": 1.0,
    "volume_profile": 0.9,
    "round_number": 0.65,
}
_HALF_LIFE_DAYS = 30.0
_MIN_TOLERANCE_PCT = 0.002
# Levels beyond this distance are historical context, not actionable support or
# resistance for the next bar, so they are not persisted as ranked levels.
MAX_LEVEL_DISTANCE_PCT = 0.15


@dataclass(frozen=True)
class SRLevel:
    """One support or resistance level."""

    price: float
    level_type: LevelType
    method: str
    strength: float
    touches: int


@dataclass(frozen=True)
class SupportResistanceSummary:
    """Ranked causal S/R picture for one ticker at one ``as_of`` instant."""

    symbol: str
    exchange: str
    as_of_utc: datetime
    reference_interval_minutes: int
    current_price: float
    atr_14: float | None
    nearest_support: float | None
    nearest_resistance: float | None
    dist_to_support_pct: float | None
    dist_to_resistance_pct: float | None
    supports: tuple[SRLevel, ...]
    resistances: tuple[SRLevel, ...]

    @property
    def levels(self) -> tuple[SRLevel, ...]:
        return (*self.supports, *self.resistances)


def load_bars(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    interval_minutes: int,
    as_of_utc: datetime | str,
) -> pd.DataFrame:
    """Load bars that have fully closed at ``as_of_utc``, oldest first."""
    as_of = ensure_utc(as_of_utc)
    frame = conn.execute(
        """
        SELECT bar_start_utc, bar_end_utc, open, high, low, close, volume
        FROM ohlcv_bars
        WHERE symbol = ? AND interval_minutes = ? AND bar_end_utc <= ?
        ORDER BY bar_start_utc
        """,
        [symbol, int(interval_minutes), as_of],
    ).fetchdf()
    for column in ("bar_start_utc", "bar_end_utc"):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    return frame.reset_index(drop=True)


def _classify(price: float, current_price: float) -> LevelType | None:
    if price < current_price:
        return "support"
    if price > current_price:
        return "resistance"
    return None


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _saturate(total: float, scale: float) -> float:
    """Map a non-negative evidence total into ``[0, 1)``."""
    if total <= 0:
        return 0.0
    return total / (total + scale)


def _recency_weight(age_end: datetime, as_of: datetime, half_life_days: float) -> float:
    age_days = max(0.0, (as_of - age_end).total_seconds() / 86400.0)
    return 0.5 ** (age_days / half_life_days)


def _true_range(bars: pd.DataFrame) -> np.ndarray:
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    if len(bars) < 2:
        return np.empty(0, dtype=float)
    previous_close = close[:-1]
    return np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - previous_close), np.abs(low[1:] - previous_close)),
    )


def _atr(bars: pd.DataFrame, period: int = ATR_PERIOD) -> float | None:
    """Wilder's ATR over closed bars; ``None`` when there is too little history."""
    if bars is None or len(bars) < period + 1:
        return None
    ranges = _true_range(bars)
    if len(ranges) < period or not np.all(np.isfinite(ranges)):
        return None
    # Wilder seeds the average with the SMA of the first `period` true ranges,
    # then applies the recursive smoothing to every later range.
    atr = float(np.mean(ranges[:period]))
    for value in ranges[period:]:
        atr = (atr * (period - 1) + float(value)) / period
    return atr if math.isfinite(atr) and atr > 0 else None


def confirmed_pivot_points(
    bars: pd.DataFrame,
    left: int,
    right: int,
    as_of: datetime,
    kind: Literal["high", "low"],
) -> list[tuple[datetime, float]]:
    """Return confirmed, unique swing pivots as ``(bar_end_utc, price)``.

    A pivot centred at index ``k`` is only confirmed once the bar at
    ``k + right`` has closed at or before ``as_of``. Nothing to the right of
    that confirmation bar influences the pivot at all.
    """
    if bars is None or len(bars) < left + right + 1:
        return []
    values = bars["high" if kind == "high" else "low"].to_numpy(dtype=float)
    ends = list(bars["bar_end_utc"])
    pivots: list[tuple[datetime, float]] = []
    for index in range(left, len(values) - right):
        confirmation_end = ends[index + right]
        if confirmation_end > as_of:
            continue
        window = values[index - left : index + right + 1]
        target = values[index]
        if kind == "high" and target != window.max():
            continue
        if kind == "low" and target != window.min():
            continue
        # A flat top/bottom is not a usable pivot; require a unique extreme.
        if np.count_nonzero(window == target) != 1:
            continue
        pivots.append((confirmation_end, float(target)))
    return pivots


def fractal_levels(
    hourly: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    as_of_utc: datetime | str,
    current_price: float,
    tolerance: float,
    half_life_days: float = _HALF_LIFE_DAYS,
) -> list[SRLevel]:
    """Cluster confirmed swing pivots into recency-weighted S/R levels."""
    as_of = ensure_utc(as_of_utc)
    if tolerance <= 0:
        tolerance = current_price * _MIN_TOLERANCE_PCT
    bars_by_name = {"1d": daily, "1h": hourly}
    pivots: list[tuple[datetime, float, float]] = []
    for name, left, right, timeframe_weight in _FRACTAL_SETTINGS:
        bars = bars_by_name[name]
        if bars is None or bars.empty:
            continue
        for kind in ("high", "low"):
            for end, price in confirmed_pivot_points(bars, left, right, as_of, kind):
                pivots.append((end, price, timeframe_weight))
    if not pivots:
        return []

    pivots.sort(key=lambda item: item[1])
    clusters: list[dict[str, object]] = []
    for end, price, timeframe_weight in pivots:
        weight = timeframe_weight * _recency_weight(end, as_of, half_life_days)
        if clusters and abs(price - float(clusters[-1]["seed"])) <= tolerance:
            items = clusters[-1]["items"]
            assert isinstance(items, list)
            items.append((price, weight))
        else:
            # Complete linkage: every member stays within `tolerance` of the
            # cluster's first (lowest) pivot, so a level band can never chain
            # across the whole 60-day range.
            clusters.append({"seed": price, "items": [(price, weight)]})

    levels: list[SRLevel] = []
    for cluster in clusters:
        items = cluster["items"]
        assert isinstance(items, list)
        total_weight = sum(weight for _, weight in items)
        weighted_price = sum(price * weight for price, weight in items) / total_weight
        level_type = _classify(weighted_price, current_price)
        if level_type is None:
            continue
        levels.append(
            SRLevel(
                price=weighted_price,
                level_type=level_type,
                method="fractal",
                strength=_clamp(
                    _METHOD_WEIGHTS["fractal"] * _saturate(total_weight, scale=2.0)
                ),
                touches=len(items),
            )
        )
    return levels


def volume_profile_levels(
    bars: pd.DataFrame,
    *,
    current_price: float,
    tolerance: float,
    bins: int = 48,
    prominence_ratio: float = 0.05,
    max_nodes: int = 4,
) -> list[SRLevel]:
    """Detect high-volume nodes from a volume-by-price histogram."""
    if bars is None or len(bars) < 5 or bins < 3:
        return []
    lows = bars["low"].to_numpy(dtype=float)
    highs = bars["high"].to_numpy(dtype=float)
    volumes = bars["volume"].to_numpy(dtype=float)
    finite = np.isfinite(lows) & np.isfinite(highs) & np.isfinite(volumes)
    if not np.any(finite):
        return []
    lows, highs, volumes = lows[finite], highs[finite], volumes[finite]
    edge_min = float(lows.min())
    edge_max = float(highs.max())
    if not math.isfinite(edge_min) or not math.isfinite(edge_max) or edge_max <= edge_min:
        return []
    width = (edge_max - edge_min) / bins
    histogram = np.zeros(bins, dtype=float)
    for low, high, volume in zip(lows, highs, volumes):
        if volume <= 0:
            continue
        low_bin = min(max(int((low - edge_min) / width), 0), bins - 1)
        high_bin = min(max(int((high - edge_min) / width), 0), bins - 1)
        high_bin = max(high_bin, low_bin)
        histogram[low_bin : high_bin + 1] += volume / (high_bin - low_bin + 1)
    peak_total = float(histogram.max())
    if not math.isfinite(peak_total) or peak_total <= 0:
        return []

    peaks, _ = find_peaks(
        histogram,
        prominence=peak_total * prominence_ratio,
        distance=max(1, bins // 16),
    )
    if len(peaks) == 0:
        return []
    ranked = peaks[np.argsort(histogram[peaks])[::-1][:max_nodes]]

    levels: list[SRLevel] = []
    for index in ranked:
        price = edge_min + (float(index) + 0.5) * width
        level_type = _classify(price, current_price)
        if level_type is None:
            continue
        touches = int(np.count_nonzero((lows - tolerance <= price) & (highs + tolerance >= price)))
        strength = _clamp(
            _METHOD_WEIGHTS["volume_profile"] * (float(histogram[index]) / peak_total)
        )
        levels.append(
            SRLevel(
                price=price,
                level_type=level_type,
                method="volume_profile",
                strength=strength,
                touches=touches,
            )
        )
    return levels


# Price-scale-aware candidate grids. The chooser targets a step between 1% and
# 4% of the current price, which keeps "round" meaningful for a HKD 30 stock
# and a KRW 1,290,000 stock alike.
_ROUND_STEP_CANDIDATES: tuple[float, ...] = (
    0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5,
    1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0,
    100.0, 200.0, 250.0, 500.0,
    1_000.0, 2_000.0, 2_500.0, 5_000.0,
    10_000.0, 20_000.0, 25_000.0, 50_000.0,
    100_000.0, 250_000.0, 500_000.0, 1_000_000.0,
)


def round_step_for_price(price: float) -> float:
    """Return the psychological round-number grid step for ``price``."""
    if not math.isfinite(price) or price <= 0:
        raise ValueError(f"price must be a positive finite number, got {price!r}.")
    lower, upper = price * 0.01, price * 0.04
    for step in _ROUND_STEP_CANDIDATES:
        if lower <= step <= upper:
            return step
    return 10 ** math.floor(math.log10(price)) / 10


def round_number_levels(
    bars: pd.DataFrame,
    *,
    as_of_utc: datetime | str,
    current_price: float,
    tolerance: float,
    window_pct: float = 0.12,
    half_life_days: float = _HALF_LIFE_DAYS,
    max_levels: int = 8,
) -> list[SRLevel]:
    """Score round-number levels by historical touches and proximity."""
    if bars is None or bars.empty:
        return []
    as_of = ensure_utc(as_of_utc)
    step = round_step_for_price(current_price)
    low = math.floor(current_price * (1.0 - window_pct) / step) * step
    high = math.ceil(current_price * (1.0 + window_pct) / step) * step
    if high <= low:
        return []
    candidate_count = int(round((high - low) / step)) + 1

    lows = bars["low"].to_numpy(dtype=float)
    highs = bars["high"].to_numpy(dtype=float)
    ends = list(bars["bar_end_utc"])
    weights = np.array(
        [_recency_weight(end, as_of, half_life_days) for end in ends],
        dtype=float,
    )

    levels: list[SRLevel] = []
    for index in range(candidate_count):
        level = low + index * step
        level_type = _classify(level, current_price)
        if level_type is None:
            continue
        touching = (lows - tolerance <= level) & (highs + tolerance >= level)
        touches = int(np.count_nonzero(touching))
        if touches == 0:
            continue
        weighted_touches = float(weights[touching].sum())
        distance_pct = abs(level - current_price) / current_price
        proximity = math.exp(-distance_pct / 0.04)
        strength = _clamp(
            _METHOD_WEIGHTS["round_number"]
            * _saturate(weighted_touches, scale=2.0)
            * proximity
        )
        if strength <= 0:
            continue
        levels.append(
            SRLevel(
                price=level,
                level_type=level_type,
                method="round_number",
                strength=strength,
                touches=touches,
            )
        )

    levels.sort(key=lambda level: level.strength, reverse=True)
    return levels[:max_levels]


def _rank_score(level: SRLevel, current_price: float, proximity_scale: float = 0.05) -> float:
    """Rank by evidence strength tempered by distance from the current price.

    ``SRLevel.strength`` records raw evidence; ranking additionally favours
    actionable nearby levels so a strong 12%-away node cannot displace a
    validated level sitting 0.2% away.
    """
    distance_pct = abs(level.price - current_price) / current_price
    closeness = 1.0 / (1.0 + distance_pct / proximity_scale)
    return level.strength * closeness


def _closed_bars(bars: pd.DataFrame | None, as_of: datetime) -> pd.DataFrame:
    """Return bars whose window has closed at ``as_of``, oldest first.

    The filter is applied even when the caller already truncated the frame:
    causality is the helper's own guarantee, not a caller convention.
    """
    columns = (
        "bar_start_utc",
        "bar_end_utc",
        "open",
        "high",
        "low",
        "close",
        "volume",
    )
    if bars is None or bars.empty:
        return pd.DataFrame(columns=columns)
    ends = pd.to_datetime(bars["bar_end_utc"], utc=True)
    closed = bars.loc[ends <= as_of].copy()
    if closed.empty:
        return closed
    closed["bar_end_utc"] = pd.to_datetime(closed["bar_end_utc"], utc=True)
    closed["bar_start_utc"] = pd.to_datetime(closed["bar_start_utc"], utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        if column in closed.columns:
            closed[column] = pd.to_numeric(
                closed[column], errors="coerce"
            ).astype("float64")
    return closed.sort_values("bar_start_utc").reset_index(drop=True)


def compute_support_resistance_from_bars(
    symbol: str,
    bars_1h: pd.DataFrame,
    bars_1d: pd.DataFrame,
    as_of_utc: datetime | str,
    *,
    reference_interval_minutes: int = DEFAULT_REFERENCE_INTERVAL_MINUTES,
    max_levels: int = 5,
    max_distance_pct: float = MAX_LEVEL_DISTANCE_PCT,
) -> SupportResistanceSummary:
    """Compute the causal S/R picture from in-memory bars.

    This is the pure core of :func:`compute_support_resistance`: it filters both
    frames to ``bar_end_utc <= as_of_utc`` before doing any work, so passing a
    full historical frame can never leak future bars into a historical snapshot.
    Keeping the frames in memory makes historical featurization ~100x faster
    than round-tripping every ``as_of`` through DuckDB.

    ``max_distance_pct`` bounds the retained levels to actionable ones around
    ``current_price``; ``strength`` still records the raw recency-weighted
    evidence, and ranking within a side is by ``strength``.
    """
    as_of = ensure_utc(as_of_utc)
    asset = ASSETS_BY_SYMBOL.get(symbol)
    if asset is None:
        raise ValueError(f"Unknown ticker {symbol!r}; not in the HengSeng universe.")
    if max_levels <= 0:
        raise ValueError(f"max_levels must be positive, got {max_levels}.")
    if max_distance_pct <= 0:
        raise ValueError(f"max_distance_pct must be positive, got {max_distance_pct}.")
    if reference_interval_minutes == HOUR_INTERVAL_MINUTES:
        reference = _closed_bars(bars_1h, as_of)
    elif reference_interval_minutes == DAY_INTERVAL_MINUTES:
        reference = _closed_bars(bars_1d, as_of)
    else:
        raise ValueError(
            f"Unsupported reference_interval_minutes {reference_interval_minutes}; "
            f"expected {HOUR_INTERVAL_MINUTES} or {DAY_INTERVAL_MINUTES}."
        )
    if reference.empty:
        raise ValueError(
            f"{symbol}: no closed {reference_interval_minutes}m bars at or before "
            f"{as_of.isoformat()}; cannot determine the current price."
        )
    current_price = float(reference["close"].iloc[-1])
    if not math.isfinite(current_price) or current_price <= 0:
        raise ValueError(f"{symbol}: invalid current price {current_price!r}.")

    hourly = _closed_bars(bars_1h, as_of)
    daily = _closed_bars(bars_1d, as_of)

    atr_14 = _atr(daily)
    if atr_14 is None:
        atr_14 = _atr(hourly)
    tolerance = max(
        (atr_14 * 0.5) if atr_14 is not None else 0.0,
        current_price * _MIN_TOLERANCE_PCT,
    )

    # Intraday bars carry a finer price/volume distribution than daily bars;
    # fall back to daily only when no hourly history exists.
    distribution_bars = hourly if not hourly.empty else daily

    levels: list[SRLevel] = []
    levels.extend(
        fractal_levels(
            hourly,
            daily,
            as_of_utc=as_of,
            current_price=current_price,
            tolerance=tolerance,
        )
    )
    levels.extend(
        volume_profile_levels(
            distribution_bars,
            current_price=current_price,
            tolerance=tolerance,
        )
    )
    levels.extend(
        round_number_levels(
            distribution_bars,
            as_of_utc=as_of,
            current_price=current_price,
            tolerance=tolerance,
        )
    )

    support_candidates = sorted(
        (
            level
            for level in levels
            if level.level_type == "support"
            and (current_price - level.price) / current_price <= max_distance_pct
        ),
        key=lambda level: _rank_score(level, current_price),
        reverse=True,
    )
    resistance_candidates = sorted(
        (
            level
            for level in levels
            if level.level_type == "resistance"
            and (level.price - current_price) / current_price <= max_distance_pct
        ),
        key=lambda level: _rank_score(level, current_price),
        reverse=True,
    )
    supports = support_candidates[:max_levels]
    resistances = resistance_candidates[:max_levels]

    # Nearest levels come from the full in-range candidate sets, not from the
    # ranked (and truncated) persisted top-N: a weak but genuinely closer level
    # must still be reported as the nearest support/resistance.
    nearest_support = (
        min(support_candidates, key=lambda level: current_price - level.price).price
        if support_candidates
        else None
    )
    nearest_resistance = (
        min(resistance_candidates, key=lambda level: level.price - current_price).price
        if resistance_candidates
        else None
    )

    return SupportResistanceSummary(
        symbol=symbol,
        exchange=asset.exchange.value,
        as_of_utc=as_of,
        reference_interval_minutes=reference_interval_minutes,
        current_price=current_price,
        atr_14=atr_14,
        nearest_support=nearest_support,
        nearest_resistance=nearest_resistance,
        dist_to_support_pct=(
            (current_price - nearest_support) / current_price * 100.0
            if nearest_support is not None
            else None
        ),
        dist_to_resistance_pct=(
            (nearest_resistance - current_price) / current_price * 100.0
            if nearest_resistance is not None
            else None
        ),
        supports=tuple(supports),
        resistances=tuple(resistances),
    )


def compute_support_resistance(
    conn: duckdb.DuckDBPyConnection,
    symbol: str,
    as_of_utc: datetime | str,
    *,
    reference_interval_minutes: int = DEFAULT_REFERENCE_INTERVAL_MINUTES,
    max_levels: int = 5,
    max_distance_pct: float = MAX_LEVEL_DISTANCE_PCT,
) -> SupportResistanceSummary:
    """Load the causal bar history, then compute the S/R picture."""
    as_of = ensure_utc(as_of_utc)
    if symbol not in ASSETS_BY_SYMBOL:
        raise ValueError(f"Unknown ticker {symbol!r}; not in the HengSeng universe.")
    hourly = load_bars(conn, symbol, HOUR_INTERVAL_MINUTES, as_of)
    daily = load_bars(conn, symbol, DAY_INTERVAL_MINUTES, as_of)
    if reference_interval_minutes == HOUR_INTERVAL_MINUTES:
        reference = hourly
    elif reference_interval_minutes == DAY_INTERVAL_MINUTES:
        reference = daily
    else:
        raise ValueError(
            f"Unsupported reference_interval_minutes {reference_interval_minutes}; "
            f"expected {HOUR_INTERVAL_MINUTES} or {DAY_INTERVAL_MINUTES}."
        )
    if reference.empty:
        raise ValueError(
            f"{symbol}: no closed {reference_interval_minutes}m bars at or before "
            f"{as_of.isoformat()}; cannot determine the current price."
        )
    return compute_support_resistance_from_bars(
        symbol,
        hourly,
        daily,
        as_of,
        reference_interval_minutes=reference_interval_minutes,
        max_levels=max_levels,
        max_distance_pct=max_distance_pct,
    )


def level_id_for(
    symbol: str,
    method: str,
    level_type: str,
    as_of_utc: datetime | str,
    price: float,
    reference_interval_minutes: int,
) -> str:
    """Deterministic identifier for a level at a given instant.

    ``reference_interval_minutes`` is part of the key so the ``60m`` and
    ``1440m`` snapshots at the same ``as_of`` instant can never collide.
    """
    key = "|".join(
        (
            symbol,
            method,
            level_type,
            str(int(reference_interval_minutes)),
            ensure_utc(as_of_utc).isoformat(),
            f"{price:.8f}",
        )
    )
    return "sr_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


def persist_support_resistance(
    conn: duckdb.DuckDBPyConnection,
    summary: SupportResistanceSummary,
) -> int:
    """Upsert every ranked level of ``summary``; returns the row count."""
    created_at = utc_now()
    rows = [
        {
            "level_id": level_id_for(
                summary.symbol,
                level.method,
                level.level_type,
                summary.as_of_utc,
                level.price,
                summary.reference_interval_minutes,
            ),
            "symbol": summary.symbol,
            "exchange": summary.exchange,
            "as_of_utc": summary.as_of_utc,
            "level_price": level.price,
            "level_type": level.level_type,
            "method": level.method,
            "strength": _clamp(level.strength),
            "touches": int(level.touches),
            "created_at": created_at,
        }
        for level in summary.levels
    ]
    return upsert_rows(conn, "support_resistance_levels", rows)
