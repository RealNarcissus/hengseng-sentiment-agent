"""Strict UTC parsing behavior."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from hengseng_agent.time_utils import ensure_utc, utc_now


def test_rejects_naive_datetime() -> None:
    with pytest.raises(ValueError, match="Naive"):
        ensure_utc(datetime(2026, 12, 1, 17, 51, 31))


def test_rejects_naive_string() -> None:
    with pytest.raises(ValueError, match="Naive"):
        ensure_utc("2026-12-01T17:51:31")


def test_rejects_empty_and_invalid_strings() -> None:
    with pytest.raises(ValueError):
        ensure_utc("")
    with pytest.raises(ValueError, match="Invalid ISO-8601"):
        ensure_utc("not-a-timestamp")


def test_rejects_non_timestamp_types() -> None:
    with pytest.raises(TypeError):
        ensure_utc(1759263091)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [None, True, False, b"2026-12-01T17:51:31Z"])
def test_rejects_none_and_other_types(value: object) -> None:
    with pytest.raises(TypeError):
        ensure_utc(value)  # type: ignore[arg-type]


def test_rejects_date_only_string() -> None:
    with pytest.raises(ValueError, match="Naive"):
        ensure_utc("2026-12-02")


def test_extreme_year_overflow_becomes_value_error() -> None:
    # Shifting 0001-01-01T00:00:00+09:00 into UTC leaves the representable
    # datetime range, which astimezone reports as OverflowError.
    with pytest.raises(ValueError, match="representable UTC range"):
        ensure_utc("0001-01-01T00:00:00+09:00")
    with pytest.raises(ValueError, match="representable UTC range"):
        ensure_utc(datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=9))))


def test_max_year_with_negative_offset_is_rejected() -> None:
    with pytest.raises(ValueError, match="representable UTC range"):
        ensure_utc("9999-12-31T23:59:59-05:00")


def test_trailing_z_converts_to_utc() -> None:
    parsed = ensure_utc("2026-12-01T17:51:31.000Z")
    assert parsed == datetime(2026, 12, 1, 17, 51, 31, tzinfo=timezone.utc)
    assert parsed.utcoffset() == timedelta(0)


def test_kst_offset_converts_to_utc() -> None:
    # Naver sample: 2026-12-02T02:42:02+09:00
    parsed = ensure_utc("2026-12-02T02:42:02+09:00")
    assert parsed == datetime(2026, 12, 1, 17, 42, 2, tzinfo=timezone.utc)
    assert parsed.utcoffset() == timedelta(0)


def test_aware_datetime_is_normalized() -> None:
    kst = datetime(2026, 12, 2, 2, 42, 2, tzinfo=timezone(timedelta(hours=9)))
    parsed = ensure_utc(kst)
    assert parsed == datetime(2026, 12, 1, 17, 42, 2, tzinfo=timezone.utc)
    assert parsed.tzinfo is not None


def test_utc_now_is_aware() -> None:
    now = utc_now()
    assert now.tzinfo is not None
    assert now.utcoffset() == timedelta(0)
