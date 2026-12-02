"""Command-line entry point for the HengSeng data pipeline.

Usage::

    python -m hengseng_agent.cli ingest-market [--symbol 0700.HK ...]
    python -m hengseng_agent.cli compute-sr [--symbol 0700.HK ...]
    python -m hengseng_agent.cli market-sync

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
from .ingestion.market import (
    DAY_INTERVAL_MINUTES,
    HOUR_INTERVAL_MINUTES,
    IngestResult,
    ingest_market,
)
from .storage.db import init_db
from .time_utils import ensure_utc, utc_now


def _as_of(value: str | None) -> datetime:
    return ensure_utc(value) if value is not None else utc_now()


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--symbol",
        action="append",
        dest="symbols",
        metavar="TICKER",
        help="Limit to one ticker; repeat for several (default: the full universe).",
    )
    parser.add_argument(
        "--as-of",
        dest="as_of",
        metavar="ISO8601",
        help="Causal cutoff with an explicit UTC offset, e.g. 2026-12-02T08:10:00Z.",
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hengseng",
        description="Sentiment-driven market data pipeline for HKEX and KRX.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest-market", help="Ingest yfinance 1h and 1d OHLCV bars.")
    _add_common_arguments(ingest)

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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    as_of = _as_of(args.as_of)
    symbols = tuple(args.symbols) if args.symbols else None
    settings = get_settings()
    conn = init_db(settings.db_path)
    try:
        if args.command in ("ingest-market", "market-sync"):
            _print_ingest(ingest_market(conn, symbols=symbols, as_of_utc=as_of))
        if args.command in ("compute-sr", "market-sync"):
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
    finally:
        conn.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
