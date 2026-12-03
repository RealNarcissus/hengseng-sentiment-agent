"""CLI argument validation and a ``compute-sr`` round trip against DuckDB."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pytest

from hengseng_agent import cli
from hengseng_agent.config import get_settings
from hengseng_agent.ingestion.market import bar_span_local
from hengseng_agent.storage.db import init_db
from hengseng_agent.storage.writers import upsert_rows
from hengseng_agent.universe import ExchangeCode

UTC = timezone.utc
HKT = ZoneInfo("Asia/Hong_Kong")
HKEX_BUCKETS: tuple[tuple[int, int], ...] = (
    (9, 30),
    (10, 30),
    (11, 30),
    (12, 30),
    (13, 30),
    (14, 30),
    (15, 30),
)


def _trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _insert_series(
    conn: duckdb.DuckDBPyConnection, symbol: str = "0700.HK", days: int = 30
) -> datetime:
    """Insert deterministic hourly/daily bars; return the last hourly bar end."""
    hourly: list[dict[str, object]] = []
    daily: list[dict[str, object]] = []
    index = 0
    last_end: datetime | None = None
    for day_index, trading_date in enumerate(_trading_days(date(2026, 9, 1), days)):
        for hour, minute in HKEX_BUCKETS:
            span = bar_span_local(
                ExchangeCode.HKEX,
                60,
                datetime.combine(trading_date, time(hour, minute), tzinfo=HKT),
            )
            start_utc, end_utc = span.to_utc()
            close = 350.0 + 4.0 * math.sin(index / 5.0)
            hourly.append(
                {
                    "bar_start_utc": start_utc,
                    "bar_end_utc": end_utc,
                    "open": close,
                    "high": close + 0.5,
                    "low": close - 0.5,
                    "close": close,
                    "volume": 1_000,
                }
            )
            last_end = end_utc
            index += 1
        span = bar_span_local(
            ExchangeCode.HKEX, 1440, datetime.combine(trading_date, time(0, 0))
        )
        start_utc, end_utc = span.to_utc()
        close = 350.0 + 3.0 * math.sin(day_index / 3.0)
        daily.append(
            {
                "bar_start_utc": start_utc,
                "bar_end_utc": end_utc,
                "open": close,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 100_000,
            }
        )
    assert last_end is not None

    ingested_at = datetime.now(UTC)
    for interval_minutes, bars in ((60, hourly), (1440, daily)):
        rows = [
            {
                "symbol": symbol,
                "exchange": "HKEX",
                "interval_minutes": interval_minutes,
                "source": "test",
                "ingested_at": ingested_at,
                **bar,
            }
            for bar in bars
        ]
        upsert_rows(conn, "ohlcv_bars", rows)
    return last_end


@pytest.mark.parametrize("command", ["compute-sr", "market-sync"])
def test_interval_minutes_rejects_unsupported_values(command: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([command, "--interval-minutes", "30"])
    assert excinfo.value.code == 2


def test_missing_command_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([])
    assert excinfo.value.code == 2


def test_compute_sr_round_trips_against_a_temp_duckdb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "cli.duckdb"
    conn = init_db(db_path)
    try:
        as_of = _insert_series(conn)
    finally:
        conn.close()

    monkeypatch.setenv("DB_PATH", str(db_path))
    get_settings.cache_clear()
    try:
        code = cli.main(
            [
                "compute-sr",
                "--symbol",
                "0700.HK",
                "--as-of",
                as_of.isoformat(),
                "--interval-minutes",
                "60",
                "--max-levels",
                "3",
            ]
        )
    finally:
        get_settings.cache_clear()

    output = capsys.readouterr().out
    assert code == 0
    assert "[sr] 0700.HK" in output
    assert "support=" in output and "resistance=" in output

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        stored = conn.execute(
            "SELECT count(*) FROM support_resistance_levels"
        ).fetchone()[0]
    finally:
        conn.close()
    assert stored > 0


def test_social_and_news_parsers_have_safe_defaults() -> None:
    parser = cli.build_parser()

    social = parser.parse_args(["ingest-social"])
    assert social.source == "all"
    assert social.lookback_days == 10
    assert social.symbols is None

    news = parser.parse_args(["ingest-news", "--lookback-days", "3", "--symbol", "0700.HK"])
    assert news.lookback_days == 3
    assert news.symbols == ["0700.HK"]

    with pytest.raises(SystemExit):
        parser.parse_args(["ingest-social", "--source", "weibo"])

    everything = parser.parse_args(["ingest-all"])
    assert everything.source == "all"
    assert everything.lookback_days == 10
    assert everything.interval_minutes == 60


def test_ingest_all_runs_every_stage_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "ingest-all.duckdb"
    init_db(db_path).close()

    calls: list[str] = []

    def fake_market(conn, *, symbols, as_of_utc, intervals=("1h", "1d")):
        calls.append("market")
        return {}

    def fake_social(conn, *, sources, as_of_utc, lookback_days, symbols):
        calls.append(f"social:{','.join(sources)}:{lookback_days}")
        return {}

    def fake_news(conn, *, as_of_utc, lookback_days, symbols):
        calls.append(f"news:{lookback_days}")
        return cli.NewsIngestReport(
            items_seen=3,
            rows_written=1,
            skipped_missing_timestamp=0,
            skipped_date_only=1,
            skipped_out_of_window=0,
            skipped_no_ticker=1,
            skipped_invalid=0,
            by_symbol={"0700.HK": 1},
        )

    def fake_sr(args, conn, as_of, symbols):
        calls.append("sr")

    monkeypatch.setattr(cli, "ingest_market", fake_market)
    monkeypatch.setattr(cli, "ingest_social", fake_social)
    monkeypatch.setattr(cli, "ingest_news", fake_news)
    monkeypatch.setattr(cli, "_run_sr", fake_sr)
    monkeypatch.setenv("DB_PATH", str(db_path))
    get_settings.cache_clear()
    try:
        code = cli.main(["ingest-all", "--lookback-days", "5"])
    finally:
        get_settings.cache_clear()

    out = capsys.readouterr().out
    assert code == 0
    assert calls == ["market", "social:lihkg,naver,telegram:5", "news:5", "sr"]
    assert "date_only=1" in out
    assert "no_ticker=1" in out


def test_as_of_requires_an_explicit_utc_offset() -> None:
    # A naive cutoff used to reach ``ingest_news`` and blow up there, after the
    # database was opened. argparse now rejects it before any work starts.
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["ingest-news", "--as-of", "2026-12-02T04:00:00"])
    assert excinfo.value.code == 2

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["ingest-social", "--as-of", "yesterday"])
    assert excinfo.value.code == 2


def test_as_of_accepts_the_utc_forms_the_pipeline_writes() -> None:
    parser = cli.build_parser()
    for raw in ("2026-12-02T04:00:00Z", "2026-12-02T13:00:00+09:00"):
        args = parser.parse_args(["ingest-news", "--as-of", raw])
        assert args.as_of == datetime(2026, 12, 2, 4, 0, tzinfo=UTC)


def test_unknown_symbol_is_rejected_before_any_actor_runs() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["ingest-news", "--symbol", "9999.HK"])
    assert excinfo.value.code == 2

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["ingest-social", "--source", "lihkg", "--symbol", "TSLA"])
    assert excinfo.value.code == 2


def test_every_universe_ticker_is_accepted_by_the_symbol_argument() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        ["ingest-market", "--symbol", "0700.HK", "--symbol", "005930.KS"]
    )
    assert args.symbols == ["0700.HK", "005930.KS"]


@pytest.mark.parametrize("command", ["ingest-social", "ingest-news", "ingest-all"])
@pytest.mark.parametrize("bad", ["0", "-3", "abc"])
def test_lookback_days_rejects_non_positive_values(command: str, bad: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([command, "--lookback-days", bad])
    assert excinfo.value.code == 2
