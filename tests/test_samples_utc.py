"""Real scraper payloads in samples/ parse to correct UTC instants."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from hengseng_agent.time_utils import ensure_utc

UTC = timezone.utc
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


def load_sample(prefix: str) -> list[dict]:
    matches = sorted(SAMPLES_DIR.glob(f"dataset_{prefix}_*.json"))
    assert len(matches) == 1, f"Expected one sample for {prefix}, found {matches}"
    payload = json.loads(matches[0].read_text(encoding="utf-8"))
    assert isinstance(payload, list) and payload
    return payload


def test_samples_directory_exists() -> None:
    assert SAMPLES_DIR.is_dir()


def test_lihkg_created_at_is_utc() -> None:
    posts = load_sample("lihkg-scraper-en")
    first = posts[0]

    assert first["created_at"].endswith("Z")
    assert ensure_utc(first["created_at"]) == datetime(
        2026, 11, 20, 5, 29, 54, tzinfo=UTC
    )
    assert ensure_utc(first["scraped_at"]) == datetime(
        2026, 12, 1, 17, 44, 30, 417000, tzinfo=UTC
    )

    for post in posts:
        parsed = ensure_utc(post["created_at"])
        assert parsed.tzinfo is not None
        assert parsed.utcoffset() == timedelta(0)


def test_naver_written_at_kst_converts_to_utc() -> None:
    posts = load_sample("naver-stock-discussion-scraper")
    first = posts[0]

    assert first["writtenAt"] == "2026-12-02T02:42:02+09:00"
    assert ensure_utc(first["writtenAt"]) == datetime(
        2026, 12, 1, 17, 42, 2, tzinfo=UTC
    )
    assert ensure_utc(first["scrapedAt"]) == datetime(
        2026, 12, 1, 17, 51, 31, 452000, tzinfo=UTC
    )

    for post in posts:
        assert "isHolderVerified" in post
        assert isinstance(post["isHolderVerified"], bool)
        assert post["writtenAt"].endswith("+09:00")
        parsed = ensure_utc(post["writtenAt"])
        assert parsed.tzinfo is not None
        assert parsed.utcoffset() == timedelta(0)


def test_telegram_message_dates_are_utc() -> None:
    rows = load_sample("telegram-scraper")
    messages = [row for row in rows if row.get("rowType") == "message"]
    assert messages

    assert ensure_utc(messages[0]["date"]) == datetime(
        2026, 11, 30, 21, 53, 5, tzinfo=UTC
    )
    assert ensure_utc(messages[0]["scrapedAt"]) == datetime(
        2026, 12, 1, 17, 55, 47, 627000, tzinfo=UTC
    )

    for message in messages:
        assert message["date"].endswith("+00:00")
        parsed = ensure_utc(message["date"])
        assert parsed.tzinfo is not None
        assert parsed.utcoffset() == timedelta(0)


def test_naive_sample_timestamp_would_be_rejected() -> None:
    # Guards the invariant: stripping the offset must not silently pass.
    with pytest.raises(ValueError, match="Naive"):
        ensure_utc("2026-12-02T02:42:02")
