"""``yfinance`` OHLCV ingestion with exact UTC bar bounds.

Yahoo's intraday index is timezone-aware in the exchange's local time and its
daily index is a naive local calendar date. Both are converted here through
one explicit bucket table per exchange, so a stored ``ohlcv_bars`` row always
carries an exact ``[bar_start_utc, bar_end_utc)`` window instead of a guessed
one.

The bucket tables below were derived from live ``yfinance`` output:

* HKEX ``1h`` emits exactly ``09:30, 10:30, 11:30, 12:30, 13:30, 14:30,
  15:30`` HKT. The ``12:30`` bucket holds the afternoon open (Yahoo never emits
  ``13:00``), and ``15:30`` runs through the closing auction to ``16:10``.
* KRX ``1h`` emits ``09:00 .. 14:00`` KST only. The ``14:00`` bucket is the
  last one Yahoo publishes, so the intraday series ends at ``15:00`` KST and
  the ``15:00-15:30`` closing tail of the continuous session is **not** in
  ``1h``. Only the ``1d`` bar spans the full ``09:00-15:30`` session, so
  intraday consumers must never treat the last ``1h`` close as the official
  closing price. The bucket table accepts a ``15:00`` bar if Yahoo ever
  publishes one.

Anything outside those tables raises instead of being written with a fabricated
window: a misaligned bar silently breaks the zero-lookahead guarantee.

Yahoo's daily endpoint also exposes the current session before settlement: its
open/high/low/volume are already populated while ``Close`` and ``Adj Close``
are ``NaN``. A single such *trailing* daily bar is skipped, logged, and reported
through :class:`BarBatch`; every other closed bar with a missing value raises.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
import yfinance as yf

from ..storage.writers import upsert_rows
from ..time_utils import ensure_utc, utc_now
from ..universe import ASSETS, ASSETS_BY_SYMBOL, AssetSpec, ExchangeCode, get_exchange

SOURCE = "yfinance"
HOUR_INTERVAL_MINUTES = 60
DAY_INTERVAL_MINUTES = 1440

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class IntervalSpec:
    """A ``yfinance`` request profile for one stored bar interval."""

    name: str
    minutes: int
    period: str


INTERVALS: dict[str, IntervalSpec] = {
    "1h": IntervalSpec(name="1h", minutes=HOUR_INTERVAL_MINUTES, period="60d"),
    "1d": IntervalSpec(name="1d", minutes=DAY_INTERVAL_MINUTES, period="2y"),
}

_INTERVAL_NAME_BY_MINUTES: dict[int, str] = {
    spec.minutes: name for name, spec in INTERVALS.items()
}


@dataclass(frozen=True)
class SkippedBar:
    """One closed bar Yahoo returned without a populated close price."""

    symbol: str
    interval: str
    bar_start_utc: datetime
    bar_end_utc: datetime
    reason: str


@dataclass(frozen=True)
class BarBatch:
    """Validated rows plus the closed bars that were explicitly skipped."""

    rows: tuple[dict[str, object], ...]
    skipped_bars: tuple[SkippedBar, ...]


@dataclass(frozen=True)
class IngestResult:
    """Rows written per interval plus skipped-bar diagnostics for one symbol."""

    written: dict[str, int]
    skipped_bars: tuple[SkippedBar, ...]


@dataclass(frozen=True)
class BarSpan:
    """An exact local bar window, later converted to UTC."""

    start_local: datetime
    end_local: datetime

    def to_utc(self) -> tuple[datetime, datetime]:
        return (
            self.start_local.astimezone(timezone.utc),
            self.end_local.astimezone(timezone.utc),
        )


# (start hour, start minute) -> (start local time, end local time)
_HKEX_HOURLY_SPANS: dict[tuple[int, int], tuple[time, time]] = {
    (9, 30): (time(9, 30), time(10, 30)),
    (10, 30): (time(10, 30), time(11, 30)),
    # 11:30 bucket covers the final 30 minutes of the morning session.
    (11, 30): (time(11, 30), time(12, 0)),
    # Yahoo buckets the 13:00-13:30 afternoon open under 12:30; accept both.
    (12, 30): (time(13, 0), time(13, 30)),
    (13, 0): (time(13, 0), time(13, 30)),
    (13, 30): (time(13, 30), time(14, 30)),
    (14, 30): (time(14, 30), time(15, 30)),
    # Continuous trading ends 16:00; the closing auction extends to 16:10.
    (15, 30): (time(15, 30), time(16, 10)),
}

_KRX_HOURLY_SPANS: dict[tuple[int, int], tuple[time, time]] = {
    (hour, 0): (time(hour, 0), time(hour + 1, 0)) for hour in range(9, 15)
}
_KRX_HOURLY_SPANS[(15, 0)] = (time(15, 0), time(15, 30))

_HOURLY_SPANS: dict[ExchangeCode, dict[tuple[int, int], tuple[time, time]]] = {
    ExchangeCode.HKEX: _HKEX_HOURLY_SPANS,
    ExchangeCode.KRX: _KRX_HOURLY_SPANS,
}

# Daily bar windows: first session open to final close (including the HKEX
# closing auction), both in exchange-local time.
_DAILY_SPANS: dict[ExchangeCode, tuple[time, time]] = {
    ExchangeCode.HKEX: (time(9, 30), time(16, 10)),
    ExchangeCode.KRX: (time(9, 0), time(15, 30)),
}

_REQUIRED_COLUMNS = ("open", "high", "low", "close")


def bar_span_local(
    exchange: ExchangeCode | str,
    interval_minutes: int,
    timestamp: datetime | pd.Timestamp,
) -> BarSpan:
    """Map a Yahoo bar timestamp to its exact exchange-local bar window.

    Timezone-aware timestamps are converted to the exchange timezone. Naive
    timestamps are interpreted as exchange-local wall time, which is exactly
    how Yahoo encodes daily bars. Unknown buckets raise ``ValueError``.
    """
    spec = get_exchange(exchange)
    tz = ZoneInfo(spec.timezone)
    local = _as_exchange_local(timestamp, tz)
    trading_date = local.date()

    if interval_minutes == DAY_INTERVAL_MINUTES:
        open_time, close_time = _DAILY_SPANS[spec.code]
        return BarSpan(
            start_local=datetime.combine(trading_date, open_time, tzinfo=tz),
            end_local=datetime.combine(trading_date, close_time, tzinfo=tz),
        )

    if interval_minutes == HOUR_INTERVAL_MINUTES:
        key = (local.hour, local.minute)
        spans = _HOURLY_SPANS[spec.code]
        if key not in spans:
            raise ValueError(
                f"Unexpected {interval_minutes}m bucket {local.isoformat()} for "
                f"{spec.code.value}; known buckets: "
                f"{sorted(f'{h:02d}:{m:02d}' for h, m in spans)}."
            )
        open_time, close_time = spans[key]
        return BarSpan(
            start_local=datetime.combine(trading_date, open_time, tzinfo=tz),
            end_local=datetime.combine(trading_date, close_time, tzinfo=tz),
        )

    raise ValueError(
        f"Unsupported bar interval {interval_minutes}m; expected "
        f"{HOUR_INTERVAL_MINUTES} or {DAY_INTERVAL_MINUTES}."
    )


def _as_exchange_local(
    timestamp: datetime | pd.Timestamp, tz: ZoneInfo
) -> datetime:
    if isinstance(timestamp, pd.Timestamp):
        if timestamp.tzinfo is None:
            return timestamp.to_pydatetime().replace(tzinfo=tz)
        return timestamp.to_pydatetime().astimezone(tz)
    if not isinstance(timestamp, datetime):
        raise TypeError(
            f"Bar timestamp must be datetime/Timestamp, got {type(timestamp).__name__}."
        )
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        return timestamp.replace(tzinfo=tz)
    return timestamp.astimezone(tz)


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _values_equal(left: object, right: object) -> bool:
    """Compare two OHLCV cells, treating two missing values as equal."""
    left_missing = _is_missing(left)
    right_missing = _is_missing(right)
    if left_missing or right_missing:
        return left_missing and right_missing
    return float(left) == float(right)  # type: ignore[arg-type]


def _flatten_columns(frame: pd.DataFrame) -> list[str]:
    """Return lower-case column labels, unwrapping Yahoo's price-level index.

    ``yfinance`` returns a ``MultiIndex`` (``Price``, ``Ticker``) even for a
    single symbol in recent releases, so the price level must be selected
    explicitly rather than flattened by position.
    """
    columns = frame.columns
    labels: list[str]
    if isinstance(columns, pd.MultiIndex):
        for level in range(columns.nlevels):
            candidates = [str(value).strip().lower() for value in columns.get_level_values(level)]
            if set(_REQUIRED_COLUMNS) <= set(candidates):
                labels = candidates
                break
        else:
            raise RuntimeError(
                "yfinance frame has a MultiIndex without OHLC columns at any "
                f"level: {columns.tolist()}."
            )
    else:
        labels = [str(value).strip().lower() for value in columns]
    return ["adj_close" if label == "adj close" else label for label in labels]


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a numeric, column-normalized copy of a raw Yahoo frame."""
    if frame is None or frame.empty or len(frame.columns) == 0:
        return pd.DataFrame(columns=list(_REQUIRED_COLUMNS))
    normalized = frame.copy()
    normalized.columns = _flatten_columns(frame)
    missing = [column for column in _REQUIRED_COLUMNS if column not in normalized.columns]
    if missing:
        raise RuntimeError(
            f"yfinance frame is missing required column(s) {missing}; "
            f"present: {list(normalized.columns)}."
        )
    for column in (*_REQUIRED_COLUMNS, "adj_close", "volume"):
        if column in normalized.columns:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    if not isinstance(normalized.index, pd.DatetimeIndex):
        raise RuntimeError(
            "yfinance frame index must be a DatetimeIndex, got "
            f"{type(normalized.index).__name__}."
        )
    return normalized.sort_index()


def _require_positive(
    value: object, *, field: str, label: str, bar_start_utc: datetime
) -> float:
    if _is_missing(value):
        raise RuntimeError(
            f"{label}: closed bar starting {bar_start_utc.isoformat()} has a "
            f"missing {field} value."
        )
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"{label}: closed bar starting {bar_start_utc.isoformat()} has a "
            f"non-numeric {field} value {value!r}."
        ) from exc
    if not math.isfinite(number) or number <= 0:
        raise RuntimeError(
            f"{label}: closed bar starting {bar_start_utc.isoformat()} has a "
            f"non-positive {field} value {number!r}."
        )
    return number


def _normalize_volume(value: object, *, label: str, bar_start_utc: datetime) -> int | None:
    if _is_missing(value):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"{label}: bar starting {bar_start_utc.isoformat()} has a "
            f"non-numeric volume {value!r}."
        ) from exc
    if not math.isfinite(number) or number < 0:
        raise RuntimeError(
            f"{label}: bar starting {bar_start_utc.isoformat()} has an invalid "
            f"volume {number!r}."
        )
    return int(round(number))


def build_bar_rows(
    asset: AssetSpec,
    interval_minutes: int,
    frame: pd.DataFrame,
    *,
    as_of_utc: datetime | str | None = None,
    ingested_at: datetime | str | None = None,
) -> BarBatch:
    """Convert a raw Yahoo frame into validated ``ohlcv_bars`` rows.

    Only bars that have fully closed at ``as_of_utc`` are written. Yahoo's
    ``1d`` endpoint publishes the current session before settlement with a
    ``NaN`` close; at most that single *trailing* daily bar is skipped, logged,
    and reported in the returned :class:`BarBatch`. Every other closed bar --
    including any closed ``1h`` bar -- with a missing value raises instead of
    being dropped, and two trailing daily bars without a close also raise.
    """
    if interval_minutes not in (HOUR_INTERVAL_MINUTES, DAY_INTERVAL_MINUTES):
        raise ValueError(f"Unsupported interval_minutes {interval_minutes}.")
    as_of = ensure_utc(as_of_utc) if as_of_utc is not None else utc_now()
    ingested = ensure_utc(ingested_at) if ingested_at is not None else utc_now()
    label = f"{asset.symbol} ({interval_minutes}m)"

    bars = normalize_frame(frame)
    if bars.empty:
        raise RuntimeError(f"yfinance returned no rows for {label}.")

    by_start: dict[datetime, dict[str, object]] = {}
    for position in range(len(bars)):
        timestamp = bars.index[position]
        row = bars.iloc[position]
        span = bar_span_local(asset.exchange, interval_minutes, timestamp)
        start_utc, end_utc = span.to_utc()
        if end_utc > as_of:
            # Not closed yet relative to the requested cutoff: never store it.
            continue
        candidate = {
            "symbol": asset.symbol,
            "exchange": asset.exchange.value,
            "interval_minutes": interval_minutes,
            "bar_start_utc": start_utc,
            "bar_end_utc": end_utc,
            "open": row.get("open"),
            "high": row.get("high"),
            "low": row.get("low"),
            "close": row.get("close"),
            "adjusted_close": row.get("adj_close"),
            "volume": row.get("volume"),
        }
        # 12:30 and 13:00 HKEX aliases can map to the same session window. Yahoo
        # emits only one today, so an exact duplicate can be collapsed but a
        # value conflict means the mapping itself is wrong: never overwrite.
        existing = by_start.get(start_utc)
        if existing is not None:
            conflicts = [
                field
                for field in ("open", "high", "low", "close", "adjusted_close", "volume")
                if not _values_equal(existing[field], candidate[field])
            ]
            if conflicts:
                raise RuntimeError(
                    f"{label}: two yfinance rows map to the bar starting "
                    f"{start_utc.isoformat()} with conflicting "
                    f"{', '.join(conflicts)}; refusing to overwrite one with "
                    "the other."
                )
        by_start[start_utc] = candidate

    if not by_start:
        raise RuntimeError(
            f"yfinance returned no closed bars for {label} as of {as_of.isoformat()}."
        )

    candidates = sorted(by_start.values(), key=lambda item: item["bar_start_utc"])  # type: ignore[arg-type]

    # Only the daily endpoint has a settlement lag: today's row carries a
    # populated open/high/low but an unpopulated close. Skip at most one such
    # trailing row, log it, and surface it to the caller; an all-NaN row is
    # malformed and still raises in validation below.
    skipped_bars: list[SkippedBar] = []
    if interval_minutes == DAY_INTERVAL_MINUTES:
        trailing_missing = 0
        while trailing_missing < len(candidates):
            tail = candidates[-1 - trailing_missing]
            if (
                _is_missing(tail["close"])
                and not _is_missing(tail["open"])
                and not _is_missing(tail["high"])
                and not _is_missing(tail["low"])
            ):
                trailing_missing += 1
            else:
                break
        if trailing_missing > 1:
            raise RuntimeError(
                f"{label}: {trailing_missing} trailing closed daily bars have a "
                "missing close; only the single end-of-day settlement row may "
                "lag behind."
            )
        if trailing_missing == 1:
            dropped = candidates.pop()
            closed_start = dropped["bar_start_utc"]
            closed_end = dropped["bar_end_utc"]
            assert isinstance(closed_start, datetime)
            assert isinstance(closed_end, datetime)
            reason = "missing close (Yahoo end-of-day settlement lag)"
            skipped_bars.append(
                SkippedBar(
                    symbol=asset.symbol,
                    interval=_INTERVAL_NAME_BY_MINUTES[interval_minutes],
                    bar_start_utc=closed_start,
                    bar_end_utc=closed_end,
                    reason=reason,
                )
            )
            LOGGER.warning(
                "%s: skipping trailing closed %s bar %s..%s: %s.",
                asset.symbol,
                _INTERVAL_NAME_BY_MINUTES[interval_minutes],
                closed_start.isoformat(),
                closed_end.isoformat(),
                reason,
            )
    if not candidates:
        raise RuntimeError(f"yfinance returned only incomplete bars for {label}.")

    rows: list[dict[str, object]] = []
    for candidate in candidates:
        start_utc = candidate["bar_start_utc"]
        assert isinstance(start_utc, datetime)
        open_ = _require_positive(candidate["open"], field="open", label=label, bar_start_utc=start_utc)
        high = _require_positive(candidate["high"], field="high", label=label, bar_start_utc=start_utc)
        low = _require_positive(candidate["low"], field="low", label=label, bar_start_utc=start_utc)
        close = _require_positive(candidate["close"], field="close", label=label, bar_start_utc=start_utc)
        tolerance = 1e-9 * max(1.0, high)
        if high < low:
            raise RuntimeError(
                f"{label}: bar starting {start_utc.isoformat()} has high {high} "
                f"below low {low}."
            )
        if high + tolerance < max(open_, close) or low - tolerance > min(open_, close):
            raise RuntimeError(
                f"{label}: bar starting {start_utc.isoformat()} violates OHLC "
                f"bounds (open={open_}, high={high}, low={low}, close={close})."
            )
        adjusted = candidate["adjusted_close"]
        adjusted_close = None if _is_missing(adjusted) else float(adjusted)  # type: ignore[arg-type]
        if adjusted_close is not None and (not math.isfinite(adjusted_close) or adjusted_close <= 0):
            raise RuntimeError(
                f"{label}: bar starting {start_utc.isoformat()} has an invalid "
                f"adjusted close {adjusted_close!r}."
            )
        rows.append(
            {
                "symbol": asset.symbol,
                "exchange": asset.exchange.value,
                "interval_minutes": interval_minutes,
                "bar_start_utc": start_utc,
                "bar_end_utc": candidate["bar_end_utc"],
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "adjusted_close": adjusted_close,
                "volume": _normalize_volume(
                    candidate["volume"], label=label, bar_start_utc=start_utc
                ),
                "source": SOURCE,
                "ingested_at": ingested,
            }
        )
    return BarBatch(rows=tuple(rows), skipped_bars=tuple(skipped_bars))


def fetch_frame(symbol: str, interval: str) -> pd.DataFrame:
    """Download one interval for one ticker; empty results raise."""
    if interval not in INTERVALS:
        raise ValueError(f"Unknown interval {interval!r}; expected {sorted(INTERVALS)}.")
    profile = INTERVALS[interval]
    try:
        frame = yf.download(
            symbol,
            period=profile.period,
            interval=profile.name,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception as exc:  # pragma: no cover - network failure path
        raise RuntimeError(
            f"yfinance download failed for {symbol} ({interval}): {exc}"
        ) from exc
    if frame is None or frame.empty:
        raise RuntimeError(f"yfinance returned an empty frame for {symbol} ({interval}).")
    return frame


def ingest_symbol(
    conn: duckdb.DuckDBPyConnection,
    asset: AssetSpec | str,
    *,
    as_of_utc: datetime | str | None = None,
    intervals: tuple[str, ...] = ("1h", "1d"),
    ingested_at: datetime | str | None = None,
) -> IngestResult:
    """Fetch, validate, and upsert one ticker; report rows and skipped bars."""
    resolved = ASSETS_BY_SYMBOL.get(asset) if isinstance(asset, str) else asset
    if resolved is None:
        raise ValueError(f"Unknown ticker {asset!r}; not in the HengSeng universe.")
    as_of = ensure_utc(as_of_utc) if as_of_utc is not None else utc_now()
    stamp = ensure_utc(ingested_at) if ingested_at is not None else utc_now()

    written: dict[str, int] = {}
    skipped_bars: list[SkippedBar] = []
    for interval in intervals:
        profile = INTERVALS.get(interval)
        if profile is None:
            raise ValueError(f"Unknown interval {interval!r}; expected {sorted(INTERVALS)}.")
        frame = fetch_frame(resolved.symbol, interval)
        batch = build_bar_rows(
            resolved,
            profile.minutes,
            frame,
            as_of_utc=as_of,
            ingested_at=stamp,
        )
        written[profile.name] = upsert_rows(conn, "ohlcv_bars", batch.rows)
        skipped_bars.extend(batch.skipped_bars)
    return IngestResult(written=written, skipped_bars=tuple(skipped_bars))


def ingest_market(
    conn: duckdb.DuckDBPyConnection,
    *,
    symbols: tuple[str, ...] | list[str] | None = None,
    as_of_utc: datetime | str | None = None,
    intervals: tuple[str, ...] = ("1h", "1d"),
) -> dict[str, IngestResult]:
    """Ingest the whole universe (or ``symbols``) at one shared cutoff."""
    as_of = ensure_utc(as_of_utc) if as_of_utc is not None else utc_now()
    stamp = utc_now()
    selected = tuple(symbols) if symbols is not None else tuple(asset.symbol for asset in ASSETS)
    unknown = [symbol for symbol in selected if symbol not in ASSETS_BY_SYMBOL]
    if unknown:
        raise ValueError(f"Unknown ticker(s) {unknown}; not in the HengSeng universe.")
    return {
        symbol: ingest_symbol(
            conn,
            symbol,
            as_of_utc=as_of,
            intervals=intervals,
            ingested_at=stamp,
        )
        for symbol in selected
    }
