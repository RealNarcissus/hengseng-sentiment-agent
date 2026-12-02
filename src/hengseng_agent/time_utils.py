"""Strict UTC timestamp helpers.

Every timestamp entering the pipeline is normalized through :func:`ensure_utc`.
Naive datetimes and timezone-less strings are rejected: guessing a timezone
would silently corrupt the zero-lookahead alignment between social posts and
market bars.
"""

from __future__ import annotations

from datetime import datetime, timezone


def ensure_utc(value: datetime | str) -> datetime:
    """Return ``value`` as a timezone-aware UTC datetime.

    Accepts ``datetime`` objects and ISO-8601 strings with an explicit offset
    (``Z``, ``+00:00``, ``+09:00``, ...). Raises ``ValueError`` for naive
    datetimes and for strings without timezone information.
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Cannot parse an empty timestamp string.")
        # datetime.fromisoformat in modern Python accepts "Z", but normalizing
        # explicitly keeps behavior identical across interpreters.
        if raw.endswith(("Z", "z")):
            raw = f"{raw[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(
                f"Invalid ISO-8601 timestamp: {value!r}. Expected an explicit "
                "UTC offset, e.g. '2026-12-01T17:51:31Z' or "
                "'2026-12-02T02:42:02+09:00'."
            ) from exc
    else:
        raise TypeError(
            f"Expected datetime or ISO-8601 string, got {type(value).__name__}."
        )

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            f"Naive timestamp is not allowed: {value!r}. All timestamps must "
            "carry an explicit UTC offset."
        )
    try:
        return parsed.astimezone(timezone.utc)
    except OverflowError as exc:
        # e.g. "0001-01-01T00:00:00+09:00": shifting into UTC leaves the
        # representable datetime range. Surface it as a parse error.
        raise ValueError(
            f"Timestamp {value!r} is outside the representable UTC range."
        ) from exc


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)
