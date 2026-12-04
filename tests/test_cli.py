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
from hengseng_agent.extraction.llm_sentiment import ExtractionReport
from hengseng_agent.ingestion.market import bar_span_local
from hengseng_agent.modeling.features import FEATURE_STAGES
from hengseng_agent.modeling.models import StageEvaluation
from hengseng_agent.modeling.pipeline import DEFAULT_REPORT_PATH, TrainingReport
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


def test_extract_signals_parser_defaults_and_overrides() -> None:
    parser = cli.build_parser()

    defaults = parser.parse_args(["extract-signals"])
    assert defaults.prompt_version == "v1"
    assert defaults.batch_size == 16
    assert defaults.max_concurrency == 3
    assert defaults.limit is None
    assert defaults.symbols is None

    overridden = parser.parse_args(
        [
            "extract-signals",
            "--prompt-version",
            "v2",
            "--batch-size",
            "12",
            "--max-concurrency",
            "2",
            "--limit",
            "5",
            "--symbol",
            "0700.HK",
        ]
    )
    assert overridden.prompt_version == "v2"
    assert overridden.batch_size == 12
    assert overridden.max_concurrency == 2
    assert overridden.limit == 5
    assert overridden.symbols == ["0700.HK"]


@pytest.mark.parametrize("bad", ["0", "-1", "abc"])
def test_extract_signals_rejects_non_positive_limits(bad: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["extract-signals", "--batch-size", bad])
    assert excinfo.value.code == 2

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["extract-signals", "--limit", bad])
    assert excinfo.value.code == 2


def test_extract_signals_prints_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "extract.duckdb"
    init_db(db_path).close()
    report = ExtractionReport(
        queued=2,
        extracted=1,
        failed=1,
        parse_rate=0.5,
        prompt_tokens=10,
        completion_tokens=4,
        finish_reasons={"stop": 1},
        error_types={"length": 1},
        latency_seconds=0.1,
        model="fake",
    )
    monkeypatch.setattr(cli, "extract_signals", lambda *args, **kwargs: report)
    monkeypatch.setenv("DB_PATH", str(db_path))
    get_settings.cache_clear()
    try:
        code = cli.main(["extract-signals"])
    finally:
        get_settings.cache_clear()

    out = capsys.readouterr().out
    assert code == 0
    assert "[extract] model=fake queued=2 extracted=1 failed=1" in out
    assert "parse_rate=0.500" in out
    assert "prompt_tokens=10" in out
    assert "completion_tokens=4" in out
    assert "finish_reasons: stop=1" in out
    assert "errors: length=1" in out


def test_extract_signals_returns_one_when_every_queued_item_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "extract-fail.duckdb"
    init_db(db_path).close()
    report = ExtractionReport(
        queued=2,
        extracted=0,
        failed=2,
        parse_rate=0.0,
        prompt_tokens=20,
        completion_tokens=8,
        finish_reasons={"length": 1},
        error_types={"length": 2},
        latency_seconds=0.1,
        model="fake",
    )
    monkeypatch.setattr(cli, "extract_signals", lambda *args, **kwargs: report)
    monkeypatch.setenv("DB_PATH", str(db_path))
    get_settings.cache_clear()
    try:
        code = cli.main(["extract-signals"])
    finally:
        get_settings.cache_clear()

    out = capsys.readouterr().out
    assert code == 1
    assert "extracted=0 failed=2" in out


def test_extract_signals_default_run_enforces_a_utc_causal_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "extract-as-of.duckdb"
    init_db(db_path).close()
    captured: dict[str, object] = {}

    def fake_extract(conn, **kwargs):
        captured.update(kwargs)
        return ExtractionReport(
            queued=0,
            extracted=0,
            failed=0,
            parse_rate=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            finish_reasons={},
            error_types={},
            latency_seconds=0.0,
            model="fake",
        )

    monkeypatch.setattr(cli, "extract_signals", fake_extract)
    monkeypatch.setenv("DB_PATH", str(db_path))
    get_settings.cache_clear()
    try:
        code = cli.main(["extract-signals"])
    finally:
        get_settings.cache_clear()

    assert code == 0
    cutoff = captured["as_of_utc"]
    assert isinstance(cutoff, datetime)
    assert cutoff.tzinfo is not None
    assert cutoff.utcoffset() == timedelta(0)


def test_train_predict_parser_defaults_and_validation() -> None:
    parser = cli.build_parser()

    defaults = parser.parse_args(["train-predict"])
    assert defaults.as_of is None
    assert defaults.model_version == "v1"
    assert defaults.cost_bps == 12.0
    assert defaults.folds == 4
    assert defaults.output == str(DEFAULT_REPORT_PATH)

    overridden = parser.parse_args(
        [
            "train-predict",
            "--as-of",
            "2026-12-03T14:00:00Z",
            "--model-version",
            "v9",
            "--cost-bps",
            "5.5",
            "--folds",
            "2",
            "--output",
            "/tmp/ablation.json",
        ]
    )
    assert overridden.as_of == datetime(2026, 12, 3, 14, 0, tzinfo=UTC)
    assert overridden.model_version == "v9"
    assert overridden.cost_bps == 5.5
    assert overridden.folds == 2
    assert overridden.output == "/tmp/ablation.json"

    parser.parse_args(["verify-predictions"])

    for bad in ("-1", "abc", "inf", "nan"):
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["train-predict", "--cost-bps", bad])
        assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["train-predict", "--folds", "0"])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["train-predict", "--as-of", "yesterday"])
    assert excinfo.value.code == 2


def _fake_training_report(report_path: Path) -> TrainingReport:
    metrics = {
        "n_rows": 10,
        "rmse": 0.01,
        "zero_baseline_rmse": 0.012,
        "directional_accuracy": 0.5,
        "spearman_ic": 0.0,
        "gross_sharpe": 0.1,
        "net_sharpe": -0.2,
        "total_net_return": -0.01,
    }
    evaluation = StageEvaluation(
        stage="price_tech",
        features=(),
        metrics={"pooled": metrics, "HKEX": metrics, "KRX": metrics},
        feature_importances={},
        folds=(),
        n_rows=10,
        n_timestamps=5,
        skipped_folds=0,
        residual_sigma=0.01,
        training_rows=50,
    )
    return TrainingReport(
        as_of_utc=datetime(2026, 12, 3, 14, 0, tzinfo=UTC),
        sentiment_window_start_utc=datetime(2026, 11, 23, 1, 0, tzinfo=UTC),
        model_version="v7",
        cost_bps=10.0,
        evaluations={"full_history": {"price_tech": evaluation}},
        forecasts=tuple(
            {"symbol": "0700.HK", "model_stage": stage} for stage in FEATURE_STAGES
        ),
        ledger_rows_written=4,
        report_path=report_path,
    )


def test_train_predict_runs_the_pipeline_and_prints_the_ablation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "train.duckdb"
    init_db(db_path).close()
    report_path = tmp_path / "ablation.json"
    captured: dict[str, object] = {}

    def fake_run(conn, **kwargs):
        captured.update(kwargs)
        return _fake_training_report(Path(kwargs["report_path"]))

    monkeypatch.setattr(cli, "run_training_and_predictions", fake_run)
    monkeypatch.setenv("DB_PATH", str(db_path))
    get_settings.cache_clear()
    try:
        code = cli.main(
            [
                "train-predict",
                "--as-of",
                "2026-12-03T14:00:00Z",
                "--model-version",
                "v7",
                "--cost-bps",
                "10",
                "--folds",
                "2",
                "--output",
                str(report_path),
            ]
        )
    finally:
        get_settings.cache_clear()

    out = capsys.readouterr().out
    assert code == 0
    assert captured["as_of_utc"] == datetime(2026, 12, 3, 14, 0, tzinfo=UTC)
    assert captured["model_version"] == "v7"
    assert captured["cost_bps"] == 10.0
    assert captured["n_folds"] == 2
    assert captured["report_path"] == str(report_path)
    assert "[train] as_of=2026-12-03T14:00:00+00:00 model_version=v7 cost_bps=10" in out
    assert "sentiment_window_start=2026-11-23T01:00:00+00:00" in out
    assert "[ablate] full_history/price_tech rows=10" in out
    assert "net_sharpe=-0.2000" in out
    assert "[predict] wrote 4 forward forecasts (1 tickers x 4 stages)" in out
    assert f"[predict] ablation report: {report_path}" in out


def test_verify_predictions_prints_the_reconciled_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "verify.duckdb"
    init_db(db_path).close()
    monkeypatch.setattr(cli, "verify_prediction_ledger", lambda conn: 3)
    monkeypatch.setenv("DB_PATH", str(db_path))
    get_settings.cache_clear()
    try:
        code = cli.main(["verify-predictions"])
    finally:
        get_settings.cache_clear()

    assert code == 0
    assert "[verify] verified=3 prediction(s)" in capsys.readouterr().out


def test_render_report_defaults_and_prints_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from hengseng_agent.reporting import ReportResult

    parser = cli.build_parser()
    defaults = parser.parse_args(["render-report"])
    assert defaults.ablation_report == str(DEFAULT_REPORT_PATH)
    assert defaults.model_version == "v1"
    assert defaults.output.endswith("hengseng_report.html")
    assert defaults.theme == "editorial"

    db_path = tmp_path / "render.duckdb"
    init_db(db_path).close()
    output = tmp_path / "report.html"
    captured: dict[str, object] = {}

    def fake_generate(conn, **kwargs):
        captured.update(kwargs)
        Path(kwargs["output_path"]).write_text("<!DOCTYPE html>", encoding="utf-8")
        return ReportResult(
            path=Path(kwargs["output_path"]),
            assets=10,
            predictions=40,
            verified=2,
            citations=17,
            payload={},
        )

    monkeypatch.setattr(cli, "generate_report", fake_generate)
    monkeypatch.setenv("DB_PATH", str(db_path))
    get_settings.cache_clear()
    try:
        code = cli.main(
            [
                "render-report",
                "--ablation-report",
                str(tmp_path / "ablation.json"),
                "--output",
                str(output),
                "--model-version",
                "v2",
                "--theme",
                "editorial",
            ]
        )
    finally:
        get_settings.cache_clear()

    out = capsys.readouterr().out
    assert code == 0
    assert captured["ablation_report_path"] == str(tmp_path / "ablation.json")
    assert captured["output_path"] == str(output)
    assert captured["model_version"] == "v2"
    assert captured["theme"] == "editorial"
    assert (
        f"[report] path={output} assets=10 predictions=40 verified=2 citations=17"
        in out
    )
