"""Exchange trading calendars in UTC, plus the zero-lookahead gate.

HKEX trades in two sessions with a lunch break; KRX trades continuously. All
public helpers take timezone-aware timestamps and return timezone-aware UTC
datetimes, so feature alignment never depends on the host machine's timezone.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from enum import Enum
from zoneinfo import ZoneInfo

from .time_utils import ensure_utc
from .universe import ExchangeCode, ExchangeSpec, get_exchange


class MarketState(str, Enum):
    OPEN = "open"
    BREAK = "break"
    CLOSED = "closed"


@dataclass(frozen=True)
class SessionWindow:
    """A trading session for one exchange on one local trading date."""

    exchange: ExchangeCode
    name: str
    start_utc: datetime
    end_utc: datetime

    def contains(self, timestamp: datetime) -> bool:
        """Return True when ``timestamp`` is inside this session (end-exclusive)."""
        return self.start_utc <= timestamp < self.end_utc


def _session_windows_for_local_date(
    spec: ExchangeSpec, trading_date: date
) -> list[SessionWindow]:
    tz = ZoneInfo(spec.timezone)
    windows: list[SessionWindow] = []
    for session in spec.sessions:
        start_local = _localize(trading_date, session.start_local, tz)
        end_local = _localize(trading_date, session.end_local, tz)
        windows.append(
            SessionWindow(
                exchange=spec.code,
                name=session.name,
                start_utc=start_local.astimezone(timezone.utc),
                end_utc=end_local.astimezone(timezone.utc),
            )
        )
    return windows


def _localize(trading_date: date, local_time: time, tz: ZoneInfo) -> datetime:
    return datetime.combine(trading_date, local_time, tzinfo=tz)


def session_windows_utc(
    exchange: ExchangeCode | str, trading_date: date
) -> list[SessionWindow]:
    """Return the exchange's sessions as UTC windows for a local trading date.

    The returned windows are end-exclusive: a timestamp exactly at a session's
    end belongs to the next state (break or closed).
    """
    if isinstance(trading_date, datetime):
        raise TypeError("trading_date must be a date, not a datetime.")
    spec = get_exchange(exchange)
    return _session_windows_for_local_date(spec, trading_date)


def market_state(exchange: ExchangeCode | str, timestamp: datetime | str) -> MarketState:
    """Classify a timestamp as OPEN, BREAK, or CLOSED for the exchange.

    Weekends are CLOSED. Public-holiday calendars are intentionally out of
    scope for this slice; market data gaps from yfinance remain the source of
    truth for which bars actually exist.
    """
    spec = get_exchange(exchange)
    ts = ensure_utc(timestamp)
    local_date = ts.astimezone(ZoneInfo(spec.timezone)).date()

    if local_date.weekday() >= 5:
        return MarketState.CLOSED

    windows = _session_windows_for_local_date(spec, local_date)
    if any(window.contains(ts) for window in windows):
        return MarketState.OPEN

    span_start = windows[0].start_utc
    span_end = windows[-1].end_utc
    if span_start <= ts < span_end:
        return MarketState.BREAK
    return MarketState.CLOSED


def is_continuous_trading(
    exchange: ExchangeCode | str, timestamp: datetime | str
) -> bool:
    """Return True when the timestamp is inside a continuous trading session."""
    return market_state(exchange, timestamp) is MarketState.OPEN


def is_market_break(exchange: ExchangeCode | str, timestamp: datetime | str) -> bool:
    """Return True during an intraday break (e.g. HKEX lunch 12:00-13:00 HKT)."""
    return market_state(exchange, timestamp) is MarketState.BREAK


def is_market_closed(exchange: ExchangeCode | str, timestamp: datetime | str) -> bool:
    """Return True outside all sessions on a trading day, or on a weekend."""
    return market_state(exchange, timestamp) is MarketState.CLOSED


def session_bar_intervals(
    exchange: ExchangeCode | str,
    trading_date: date,
    bar_minutes: int = 5,
    *,
    allow_partial_end: bool = False,
) -> list[tuple[datetime, datetime]]:
    """Build aligned bar intervals for every session on ``trading_date``.

    Each interval is ``(start_utc, end_utc)`` and is left-closed/right-open.
    By default the interval length must divide each session exactly; otherwise a
    partial bar would be silently misaligned with market data, so this raises.
    With ``allow_partial_end=True`` a truncated final interval
    ``[cursor, window.end_utc)`` is appended instead (e.g. 60-minute bars on
    HKEX's 150-minute morning session yield a 30-minute closing bar).
    """
    if isinstance(trading_date, datetime):
        raise TypeError("trading_date must be a date, not a datetime.")
    if bar_minutes <= 0:
        raise ValueError(f"bar_minutes must be positive, got {bar_minutes}.")
    if trading_date.weekday() >= 5:
        return []

    step = timedelta(minutes=bar_minutes)
    intervals: list[tuple[datetime, datetime]] = []
    for window in session_windows_utc(exchange, trading_date):
        duration = window.end_utc - window.start_utc
        if duration % step and not allow_partial_end:
            raise ValueError(
                f"{bar_minutes}-minute bars do not evenly divide session "
                f"{window.name!r} of {window.exchange.value} "
                f"({duration} not a multiple of {step})."
            )
        cursor = window.start_utc
        while cursor < window.end_utc:
            interval_end = min(cursor + step, window.end_utc)
            intervals.append((cursor, interval_end))
            cursor = interval_end
    return intervals


def is_eligible_for_target_bar(
    item_published_utc: datetime | str, context_bar_close_utc: datetime | str
) -> bool:
    """Zero-lookahead gate for a feature predicting bar ``t+1``.

    A post/news item may only be used when it was published at or before the
    close of the context bar ``t``. Both timestamps must be timezone-aware;
    naive input raises ``ValueError`` through :func:`ensure_utc`.
    """
    published = ensure_utc(item_published_utc)
    bar_close = ensure_utc(context_bar_close_utc)
    return published <= bar_close
