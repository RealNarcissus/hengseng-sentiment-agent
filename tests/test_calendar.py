"""Exchange session math and zero-lookahead gating."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from hengseng_agent.calendar import (
    MarketState,
    is_eligible_for_target_bar,
    is_market_break,
    is_continuous_trading,
    is_market_closed,
    market_state,
    session_bar_intervals,
    session_windows_utc,
)
from hengseng_agent.universe import ExchangeCode

UTC = timezone.utc
TRADING_DAY = date(2026, 12, 2)  # Wednesday


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def test_hkex_windows_are_utc_aligned() -> None:
    windows = session_windows_utc(ExchangeCode.HKEX, TRADING_DAY)
    assert [(w.name, w.start_utc, w.end_utc) for w in windows] == [
        ("morning", utc(2026, 12, 2, 1, 30), utc(2026, 12, 2, 4, 0)),
        ("afternoon", utc(2026, 12, 2, 5, 0), utc(2026, 12, 2, 8, 0)),
    ]


def test_hkex_lunch_break() -> None:
    # 12:00-13:00 HKT == 04:00-05:00 UTC
    assert is_continuous_trading(ExchangeCode.HKEX, utc(2026, 12, 2, 1, 30))
    assert is_continuous_trading(ExchangeCode.HKEX, utc(2026, 12, 2, 3, 59, 59))
    assert is_market_break(ExchangeCode.HKEX, utc(2026, 12, 2, 4, 0))
    assert is_market_break(ExchangeCode.HKEX, utc(2026, 12, 2, 4, 30))
    assert is_market_break(ExchangeCode.HKEX, utc(2026, 12, 2, 4, 59, 59))
    assert is_continuous_trading(ExchangeCode.HKEX, utc(2026, 12, 2, 5, 0))
    assert is_continuous_trading(ExchangeCode.HKEX, utc(2026, 12, 2, 7, 59, 59))
    assert is_market_closed(ExchangeCode.HKEX, utc(2026, 12, 2, 8, 0))


def test_krx_continuous_session() -> None:
    # 09:00-15:30 KST == 00:00-06:30 UTC
    assert is_continuous_trading(ExchangeCode.KRX, utc(2026, 12, 2, 0, 0))
    assert is_continuous_trading(ExchangeCode.KRX, utc(2026, 12, 2, 3, 0))
    assert is_continuous_trading(ExchangeCode.KRX, utc(2026, 12, 2, 6, 29, 59))
    assert is_market_closed(ExchangeCode.KRX, utc(2026, 12, 2, 6, 30))
    assert is_market_closed(ExchangeCode.KRX, utc(2026, 12, 2, 23, 59))
    assert market_state(ExchangeCode.KRX, utc(2026, 12, 2, 3, 0)) is MarketState.OPEN


def test_bar_intervals_cover_sessions_without_partials() -> None:
    hkex_bars = session_bar_intervals(ExchangeCode.HKEX, TRADING_DAY, bar_minutes=5)
    # 150 minutes morning + 180 minutes afternoon, 5-minute bars.
    assert len(hkex_bars) == 66
    assert hkex_bars[0][0] == utc(2026, 12, 2, 1, 30)
    assert hkex_bars[29][1] == utc(2026, 12, 2, 4, 0)
    assert hkex_bars[30][0] == utc(2026, 12, 2, 5, 0)
    assert hkex_bars[-1][1] == utc(2026, 12, 2, 8, 0)

    krx_bars = session_bar_intervals(ExchangeCode.KRX, TRADING_DAY, bar_minutes=5)
    assert len(krx_bars) == 78
    assert krx_bars[0][0] == utc(2026, 12, 2, 0, 0)
    assert krx_bars[-1][1] == utc(2026, 12, 2, 6, 30)

    for start, end in hkex_bars + krx_bars:
        assert end - start == timedelta(minutes=5)
        assert start.tzinfo is not None and start.utcoffset() == timedelta(0)


def test_bar_interval_rejects_non_divisible_length() -> None:
    with pytest.raises(ValueError, match="do not evenly divide"):
        session_bar_intervals(ExchangeCode.HKEX, TRADING_DAY, bar_minutes=7)
    with pytest.raises(ValueError, match="positive"):
        session_bar_intervals(ExchangeCode.KRX, TRADING_DAY, bar_minutes=0)


def test_weekend_is_closed_and_has_no_bars() -> None:
    saturday = date(2026, 12, 5)
    assert session_bar_intervals(ExchangeCode.HKEX, saturday) == []
    assert market_state(ExchangeCode.HKEX, utc(2026, 12, 5, 3, 0)) is MarketState.CLOSED


def test_zero_lookahead_boundary() -> None:
    bar_close = utc(2026, 12, 2, 8, 0)
    assert is_eligible_for_target_bar(utc(2026, 12, 2, 7, 59, 59), bar_close)
    assert is_eligible_for_target_bar(bar_close, bar_close)  # <= passes
    assert not is_eligible_for_target_bar(utc(2026, 12, 2, 8, 0, 1), bar_close)


def test_zero_lookahead_rejects_naive_timestamps() -> None:
    with pytest.raises(ValueError, match="Naive"):
        is_eligible_for_target_bar(datetime(2026, 12, 2, 8, 0), utc(2026, 12, 2, 8, 0))
    with pytest.raises(ValueError, match="Naive"):
        is_eligible_for_target_bar(utc(2026, 12, 2, 8, 0), datetime(2026, 12, 2, 8, 0))


def test_pre_open_timestamp_is_closed() -> None:
    # 09:29:59 HKT, one second before the HKEX morning session.
    assert market_state(ExchangeCode.HKEX, utc(2026, 12, 2, 1, 29, 59)) is MarketState.CLOSED
    assert is_market_closed(ExchangeCode.HKEX, utc(2026, 12, 2, 1, 29, 59))


def test_zero_lookahead_rejects_single_microsecond_lookahead() -> None:
    bar_close = utc(2026, 12, 2, 8, 0)
    assert is_eligible_for_target_bar(bar_close, bar_close)
    assert not is_eligible_for_target_bar(
        bar_close + timedelta(microseconds=1), bar_close
    )


def test_partial_end_interval_is_rejected_by_default() -> None:
    with pytest.raises(ValueError, match="do not evenly divide"):
        session_bar_intervals(ExchangeCode.HKEX, TRADING_DAY, bar_minutes=60)


def test_allow_partial_end_appends_truncated_final_bar() -> None:
    hkex_bars = session_bar_intervals(
        ExchangeCode.HKEX, TRADING_DAY, bar_minutes=60, allow_partial_end=True
    )
    assert hkex_bars == [
        (utc(2026, 12, 2, 1, 30), utc(2026, 12, 2, 2, 30)),
        (utc(2026, 12, 2, 2, 30), utc(2026, 12, 2, 3, 30)),
        (utc(2026, 12, 2, 3, 30), utc(2026, 12, 2, 4, 0)),
        (utc(2026, 12, 2, 5, 0), utc(2026, 12, 2, 6, 0)),
        (utc(2026, 12, 2, 6, 0), utc(2026, 12, 2, 7, 0)),
        (utc(2026, 12, 2, 7, 0), utc(2026, 12, 2, 8, 0)),
    ]

    krx_bars = session_bar_intervals(
        ExchangeCode.KRX, TRADING_DAY, bar_minutes=60, allow_partial_end=True
    )
    assert krx_bars[0] == (utc(2026, 12, 2, 0, 0), utc(2026, 12, 2, 1, 0))
    assert krx_bars[-1] == (utc(2026, 12, 2, 6, 0), utc(2026, 12, 2, 6, 30))
    assert len(krx_bars) == 7

    for start, end in hkex_bars + krx_bars:
        assert end > start
        assert start.utcoffset() == timedelta(0)
        assert end.utcoffset() == timedelta(0)
