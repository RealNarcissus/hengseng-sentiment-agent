"""Command-line entry point for the HengSeng data pipeline.

Usage::

    python -m hengseng_agent.cli ingest-market [--symbol 0700.HK ...]
    python -m hengseng_agent.cli ingest-news [--lookback-days 10]
    python -m hengseng_agent.cli ingest-social [--source all]
    python -m hengseng_agent.cli compute-sr [--symbol 0700.HK ...]
    python -m hengseng_agent.cli market-sync
    python -m hengseng_agent.cli ingest-all
    python -m hengseng_agent.cli train-predict [--as-of ...] [--output PATH]
    python -m hengseng_agent.cli verify-predictions
    python -m hengseng_agent.cli render-report [--ablation-report PATH] [--output PATH]

Every command opens ``Settings.db_path`` through :func:`init_db`, so the schema
is created on a fresh checkout before the first write.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime

from .analytics.support_resistance import (
    SupportResistanceSummary,
    compute_support_resistance,
    persist_support_resistance,
)
from .config import get_settings
from .extraction.llm_sentiment import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_PROMPT_VERSION,
    ExtractionReport,
    extract_signals,
)
from .ingestion.apify_social import (
    DEFAULT_LOOKBACK_DAYS,
    SocialIngestReport,
    ingest_social,
)
from .ingestion.exa_news import NewsIngestReport, ingest_news
from .ingestion.market import (
    DAY_INTERVAL_MINUTES,
    HOUR_INTERVAL_MINUTES,
    IngestResult,
    ingest_market,
)
from .modeling.features import FEATURE_STAGES
from .modeling.models import DEFAULT_COST_BPS, N_FOLDS
from .modeling.pipeline import (
    DEFAULT_REPORT_PATH,
    TrainingReport,
    run_training_and_predictions,
    verify_prediction_ledger,
)
from .reporting import (
    DEFAULT_HTML_REPORT_PATH,
    DEFAULT_REPORT_THEME,
    REPORT_THEMES,
    generate_report,
)
from .storage.db import init_db
from .time_utils import ensure_utc, utc_now
from .universe import ASSETS

SOCIAL_SOURCES: tuple[str, ...] = ("lihkg", "naver", "telegram")


def _utc_timestamp(value: str) -> datetime:
    """``argparse`` type for ``--as-of``: an ISO-8601 instant with an offset.

    Validating here rather than after parsing means a typo exits with argparse's
    usual usage message and status 2 *before* the database is opened or a network
    actor is paid for.
    """
    try:
        return ensure_utc(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _universe_symbol(value: str) -> str:
    """``argparse`` type for ``--symbol``: must be a tracked ticker."""
    if value not in {asset.symbol for asset in ASSETS}:
        known = ", ".join(asset.symbol for asset in ASSETS)
        raise argparse.ArgumentTypeError(
            f"unknown ticker {value!r}; not in the HengSeng universe ({known})"
        )
    return value


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--symbol",
        action="append",
        dest="symbols",
        metavar="TICKER",
        type=_universe_symbol,
        help="Limit to one ticker; repeat for several (default: the full universe).",
    )
    parser.add_argument(
        "--as-of",
        dest="as_of",
        metavar="ISO8601",
        type=_utc_timestamp,
        help="Causal cutoff with an explicit UTC offset, e.g. 2026-12-02T08:10:00Z.",
    )


def _positive_int(value: str) -> int:
    """``argparse`` type for positive integer flags like ``--lookback-days``."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {parsed}")
    return parsed


def _non_negative_float(value: str) -> float:
    """``argparse`` type for a finite, non-negative float (e.g. bps costs)."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if not (parsed >= 0.0) or parsed == float("inf"):
        raise argparse.ArgumentTypeError(
            f"must be a finite non-negative number, got {value!r}"
        )
    return parsed


def _add_lookback_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lookback-days",
        type=_positive_int,
        default=DEFAULT_LOOKBACK_DAYS,
        metavar="N",
        help=f"Social/news window in whole days (default: {DEFAULT_LOOKBACK_DAYS}).",
    )


def _print_ingest(results: dict[str, IngestResult]) -> None:
    total: dict[str, int] = {}
    for symbol, result in results.items():
        for interval, written in result.written.items():
            total[interval] = total.get(interval, 0) + written
        rendered = " ".join(
            f"{interval}={written}" for interval, written in result.written.items()
        )
        print(f"[ingest] {symbol}: {rendered}")
        for skipped in result.skipped_bars:
            print(
                f"[ingest] {symbol} ({skipped.interval}): skipped 1 trailing bar "
                f"{skipped.bar_start_utc.isoformat()}.."
                f"{skipped.bar_end_utc.isoformat()} with {skipped.reason}"
            )
    rendered_total = " ".join(f"{interval}={written}" for interval, written in total.items())
    print(f"[ingest] total rows upserted: {rendered_total}")


def _print_summary(summary: SupportResistanceSummary) -> None:
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    print(
        f"[sr] {summary.symbol} as_of={summary.as_of_utc.isoformat()} "
        f"price={summary.current_price:.4f} atr14={fmt(summary.atr_14)}"
    )
    print(
        f"      support={fmt(summary.nearest_support)} "
        f"({fmt(summary.dist_to_support_pct)}%) "
        f"resistance={fmt(summary.nearest_resistance)} "
        f"({fmt(summary.dist_to_resistance_pct)}%)"
    )
    for label, levels in (("support", summary.supports), ("resistance", summary.resistances)):
        for level in levels:
            print(
                f"      {label:<10} {level.price:>14.4f} "
                f"method={level.method:<14} strength={level.strength:.3f} "
                f"touches={level.touches}"
            )


def _print_social(reports: dict[str, SocialIngestReport]) -> None:
    for source, report in reports.items():
        print(
            f"[social] {source}: items={report.items_seen} rows={report.rows_written} "
            f"out_of_window={report.skipped_out_of_window} "
            f"unmatched={report.skipped_no_ticker} invalid={report.skipped_invalid}"
        )
        if report.by_symbol:
            rendered = " ".join(
                f"{symbol}={count}" for symbol, count in sorted(report.by_symbol.items())
            )
            print(f"[social] {source} rows by ticker: {rendered}")
        if report.channel_subscribers:
            rendered = " ".join(
                f"{channel}={count}"
                for channel, count in sorted(report.channel_subscribers.items())
            )
            print(f"[social] {source} followers: {rendered}")
        for run_id in report.run_ids:
            print(f"[social] {source} apify run: {run_id}")


def _print_news(report: NewsIngestReport) -> None:
    print(
        f"[news] exa: items={report.items_seen} rows={report.rows_written} "
        f"missing_published_time={report.skipped_missing_timestamp} "
        f"date_only={report.skipped_date_only} "
        f"no_ticker={report.skipped_no_ticker} "
        f"out_of_window={report.skipped_out_of_window} "
        f"invalid={report.skipped_invalid}"
    )
    if report.by_symbol:
        rendered = " ".join(
            f"{symbol}={count}" for symbol, count in sorted(report.by_symbol.items())
        )
        print(f"[news] rows by ticker: {rendered}")


def _print_extraction(report: ExtractionReport) -> None:
    print(
        f"[extract] model={report.model} queued={report.queued} "
        f"extracted={report.extracted} failed={report.failed} "
        f"parse_rate={report.parse_rate:.3f} "
        f"prompt_tokens={report.prompt_tokens} "
        f"completion_tokens={report.completion_tokens} "
        f"latency={report.latency_seconds:.2f}s"
    )
    if report.finish_reasons:
        rendered = " ".join(
            f"{reason}={count}"
            for reason, count in sorted(report.finish_reasons.items())
        )
        print(f"[extract] finish_reasons: {rendered}")
    if report.error_types:
        rendered = " ".join(
            f"{error_type}={count}"
            for error_type, count in sorted(report.error_types.items())
        )
        print(f"[extract] errors: {rendered}")


def _format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _print_training(report: TrainingReport) -> None:
    print(
        f"[train] as_of={report.as_of_utc.isoformat()} "
        f"model_version={report.model_version} cost_bps={report.cost_bps:g}"
    )
    print(
        "[train] sentiment_window_start="
        f"{report.sentiment_window_start_utc.isoformat()}"
    )
    for regime, stages in report.evaluations.items():
        for stage, evaluation in stages.items():
            metrics = evaluation.metrics["pooled"]
            print(
                f"[ablate] {regime}/{stage} rows={metrics['n_rows']} "
                f"rmse={_format_metric(metrics['rmse'])} "
                f"zero_rmse={_format_metric(metrics['zero_baseline_rmse'])} "
                f"dir={_format_metric(metrics['directional_accuracy'])} "
                f"ic={_format_metric(metrics['spearman_ic'])} "
                f"gross_sharpe={_format_metric(metrics['gross_sharpe'])} "
                f"net_sharpe={_format_metric(metrics['net_sharpe'])} "
                f"net_return={_format_metric(metrics['total_net_return'])}"
            )
    tickers = len({forecast["symbol"] for forecast in report.forecasts})
    print(
        f"[predict] wrote {report.ledger_rows_written} forward forecasts "
        f"({tickers} tickers x {len(FEATURE_STAGES)} stages)"
    )
    if report.report_path is not None:
        print(f"[predict] ablation report: {report.report_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hengseng",
        description="Sentiment-driven market data pipeline for HKEX and KRX.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest-market", help="Ingest yfinance 1h and 1d OHLCV bars.")
    _add_common_arguments(ingest)

    social = subparsers.add_parser(
        "ingest-social",
        help="Ingest LIHKG, Naver and/or Telegram posts through Apify.",
    )
    _add_common_arguments(social)
    _add_lookback_argument(social)
    social.add_argument(
        "--source",
        choices=(*SOCIAL_SOURCES, "all"),
        default="all",
        help="Social platform to ingest (default: all).",
    )

    news = subparsers.add_parser("ingest-news", help="Ingest news articles through Exa.")
    _add_common_arguments(news)
    _add_lookback_argument(news)

    extract = subparsers.add_parser(
        "extract-signals",
        help="Extract structured bilingual sentiment signals with the LLM.",
    )
    _add_common_arguments(extract)
    extract.add_argument(
        "--prompt-version",
        default=DEFAULT_PROMPT_VERSION,
        help=(
            "Prompt/schema version used for incremental resume "
            f"(default: {DEFAULT_PROMPT_VERSION})."
        ),
    )
    extract.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
        metavar="N",
        help=f"Posts per micro-batch (default: {DEFAULT_BATCH_SIZE}).",
    )
    extract.add_argument(
        "--max-concurrency",
        type=_positive_int,
        default=DEFAULT_MAX_CONCURRENCY,
        metavar="N",
        help=f"Concurrent batches (default: {DEFAULT_MAX_CONCURRENCY}).",
    )
    extract.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Process at most N queued items (default: all un-extracted).",
    )

    compute = subparsers.add_parser(
        "compute-sr", help="Compute and persist causal support/resistance levels."
    )
    _add_common_arguments(compute)
    compute.add_argument(
        "--interval-minutes",
        type=int,
        choices=(HOUR_INTERVAL_MINUTES, DAY_INTERVAL_MINUTES),
        default=HOUR_INTERVAL_MINUTES,
        help="Reference interval for the current price (60 or 1440; default: 60).",
    )
    compute.add_argument(
        "--max-levels",
        type=int,
        default=5,
        help="Maximum ranked supports and resistances per side (default: 5).",
    )

    sync = subparsers.add_parser(
        "market-sync", help="Ingest market bars, then compute and persist S/R levels."
    )
    _add_common_arguments(sync)
    sync.add_argument(
        "--interval-minutes",
        type=int,
        choices=(HOUR_INTERVAL_MINUTES, DAY_INTERVAL_MINUTES),
        default=HOUR_INTERVAL_MINUTES,
    )
    sync.add_argument("--max-levels", type=int, default=5)

    everything = subparsers.add_parser(
        "ingest-all",
        help="Run market, social, news and support/resistance ingestion in order.",
    )
    _add_common_arguments(everything)
    _add_lookback_argument(everything)
    everything.add_argument(
        "--source",
        choices=(*SOCIAL_SOURCES, "all"),
        default="all",
        help="Social platform to ingest (default: all).",
    )
    everything.add_argument(
        "--interval-minutes",
        type=int,
        choices=(HOUR_INTERVAL_MINUTES, DAY_INTERVAL_MINUTES),
        default=HOUR_INTERVAL_MINUTES,
    )
    everything.add_argument("--max-levels", type=int, default=5)

    train = subparsers.add_parser(
        "train-predict",
        help=(
            "Run the purged walk-forward ablation, then write forward "
            "next-bar forecasts for every ticker and stage."
        ),
    )
    train.add_argument(
        "--as-of",
        dest="as_of",
        metavar="ISO8601",
        type=_utc_timestamp,
        help="Causal cutoff with an explicit UTC offset (default: now).",
    )
    train.add_argument(
        "--model-version",
        default="v1",
        help="Model version recorded in prediction_ledger (default: v1).",
    )
    train.add_argument(
        "--cost-bps",
        type=_non_negative_float,
        default=DEFAULT_COST_BPS,
        metavar="BPS",
        help=f"One-way cost per position change in basis points (default: {DEFAULT_COST_BPS:g}).",
    )
    train.add_argument(
        "--folds",
        type=_positive_int,
        default=N_FOLDS,
        metavar="N",
        help=f"Walk-forward folds per regime (default: {N_FOLDS}).",
    )
    train.add_argument(
        "--output",
        dest="output",
        metavar="PATH",
        default=str(DEFAULT_REPORT_PATH),
        help=f"Ablation JSON report path (default: {DEFAULT_REPORT_PATH}).",
    )

    subparsers.add_parser(
        "verify-predictions",
        help="Reconcile unverified prediction_ledger rows against realized 1h bars.",
    )

    render = subparsers.add_parser(
        "render-report",
        help=(
            "Render the standalone interactive HTML report from the ablation "
            "JSON, live DuckDB tables and the golden-eval baseline."
        ),
    )
    render.add_argument(
        "--ablation-report",
        dest="ablation_report",
        metavar="PATH",
        default=str(DEFAULT_REPORT_PATH),
        help=f"Slice 4 ablation JSON (default: {DEFAULT_REPORT_PATH}).",
    )
    render.add_argument(
        "--output",
        dest="output",
        metavar="PATH",
        default=str(DEFAULT_HTML_REPORT_PATH),
        help=f"HTML output path (default: {DEFAULT_HTML_REPORT_PATH}).",
    )
    render.add_argument(
        "--model-version",
        default="v1",
        help="prediction_ledger model_version to render (default: v1).",
    )
    render.add_argument(
        "--theme",
        choices=REPORT_THEMES,
        default=DEFAULT_REPORT_THEME,
        help=f"Visual report layout theme (default: {DEFAULT_REPORT_THEME}).",
    )
    return parser


def _run_social(args: argparse.Namespace, conn, as_of: datetime, symbols):
    sources = SOCIAL_SOURCES if args.source == "all" else (args.source,)
    reports = ingest_social(
        conn,
        sources=sources,
        as_of_utc=as_of,
        lookback_days=args.lookback_days,
        symbols=symbols,
    )
    _print_social(reports)


def _run_news(args: argparse.Namespace, conn, as_of: datetime, symbols):
    report = ingest_news(
        conn,
        as_of_utc=as_of,
        lookback_days=args.lookback_days,
        symbols=symbols,
    )
    _print_news(report)


def _run_extract(
    args: argparse.Namespace, conn, as_of: datetime, symbols
) -> ExtractionReport:
    report = extract_signals(
        conn,
        symbols=symbols,
        as_of_utc=as_of,
        limit=args.limit,
        prompt_version=args.prompt_version,
        batch_size=args.batch_size,
        max_concurrency=args.max_concurrency,
    )
    _print_extraction(report)
    return report


def _run_sr(args: argparse.Namespace, conn, as_of: datetime, symbols) -> None:
    targets = symbols or tuple(
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT symbol FROM ohlcv_bars ORDER BY symbol"
        ).fetchall()
    )
    if not targets:
        raise RuntimeError("No ingested bars found; run ingest-market first.")
    for symbol in targets:
        summary = compute_support_resistance(
            conn,
            symbol,
            as_of,
            reference_interval_minutes=args.interval_minutes,
            max_levels=args.max_levels,
        )
        persist_support_resistance(conn, summary)
        _print_summary(summary)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # ``--as-of`` is already a UTC datetime and ``--symbol`` is already a known
    # ticker: argparse rejected anything else before this point. Commands that
    # take neither (verify-predictions) fall back to the current instant.
    as_of = getattr(args, "as_of", None) or utc_now()
    symbols = tuple(args.symbols) if getattr(args, "symbols", None) else None
    settings = get_settings()
    conn = init_db(settings.db_path)
    exit_code = 0
    try:
        if args.command in ("ingest-market", "market-sync", "ingest-all"):
            _print_ingest(ingest_market(conn, symbols=symbols, as_of_utc=as_of))
        if args.command in ("ingest-social", "ingest-all"):
            _run_social(args, conn, as_of, symbols)
        if args.command in ("ingest-news", "ingest-all"):
            _run_news(args, conn, as_of, symbols)
        if args.command == "extract-signals":
            report = _run_extract(args, conn, as_of, symbols)
            if report.queued > 0 and report.extracted == 0 and report.failed > 0:
                exit_code = 1
        if args.command in ("compute-sr", "market-sync", "ingest-all"):
            _run_sr(args, conn, as_of, symbols)
        if args.command == "train-predict":
            report = run_training_and_predictions(
                conn,
                as_of_utc=as_of,
                model_version=args.model_version,
                cost_bps=args.cost_bps,
                report_path=args.output,
                n_folds=args.folds,
            )
            _print_training(report)
        if args.command == "verify-predictions":
            verified = verify_prediction_ledger(conn)
            print(f"[verify] verified={verified} prediction(s)")
        if args.command == "render-report":
            result = generate_report(
                conn,
                ablation_report_path=args.ablation_report,
                output_path=args.output,
                model_version=args.model_version,
                theme=args.theme,
            )
            print(
                f"[report] path={result.path} assets={result.assets} "
                f"predictions={result.predictions} verified={result.verified} "
                f"citations={result.citations}"
            )
    finally:
        conn.close()
    return exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
