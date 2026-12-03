"""Live golden eval for the LLM sentiment extractor.

Run from the project root::

    .venv/bin/python -m tests.eval_extraction
    .venv/bin/python -m tests.eval_extraction --batch-size 16 --max-concurrency 3

The script runs against the configured live provider (``LLM_BASE_URL`` /
``LLM_MODEL`` / ``LLM_API_KEY``) over the real items in
``tests/fixtures/golden_eval_items.json`` and reports ``overall``, ``dev``, and
``held_out`` metrics separately. It prints schema parse rate, direction
accuracy, sarcasm F1, off-topic rejection accuracy, crowd-price accuracy, token
usage, latency, and per-item misses.

Scoring itself lives in :mod:`hengseng_agent.extraction.evaluation` so the
offline test suite can exercise it without a network call.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from hengseng_agent.config import get_settings
from hengseng_agent.extraction.evaluation import (
    EvalMetrics,
    format_metrics,
    load_golden_items,
    score_predictions,
)
from hengseng_agent.extraction.llm_sentiment import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    AsyncSentimentExtractor,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_eval_items.json"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {parsed}")
    return parsed


async def run_live(
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    model: str | None = None,
    fixture_path: Path = FIXTURE_PATH,
) -> tuple[EvalMetrics, EvalMetrics, EvalMetrics, dict[str, object]]:
    """Run the golden set against the live provider and score every split."""

    from openai import AsyncOpenAI

    settings = get_settings()
    items = load_golden_items(fixture_path)
    dev_items = tuple(item for item in items if item.split == "dev")
    held_out_items = tuple(item for item in items if item.split == "held_out")
    resolved_model = model or settings.llm_model
    client = AsyncOpenAI(
        api_key=settings.require_llm_api_key(),
        base_url=settings.llm_base_url,
        max_retries=0,
        timeout=DEFAULT_REQUEST_TIMEOUT_SECONDS,
    )
    try:
        extractor = AsyncSentimentExtractor(
            client=client,
            model=resolved_model,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
        )
        result = await extractor.extract_items(
            [item.to_extraction_item() for item in items]
        )
    finally:
        await client.close()

    overall = score_predictions(
        items,
        result.signals,
        latency_seconds=result.latency_seconds,
        finish_reasons=result.finish_reasons,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
    )
    dev = score_predictions(dev_items, result.signals)
    held_out = score_predictions(held_out_items, result.signals)
    summary: dict[str, object] = {
        "model": resolved_model,
        "items": len(items),
        "dev_items": len(dev_items),
        "held_out_items": len(held_out_items),
        "signals": len(result.signals),
        "failures": len(result.failures),
        "error_types": dict(Counter(f.error_type for f in result.failures)),
    }
    return overall, dev, held_out, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Live golden eval for the HengSeng LLM sentiment extractor."
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
        metavar="N",
        help=f"Items per micro-batch (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--max-concurrency",
        type=_positive_int,
        default=DEFAULT_MAX_CONCURRENCY,
        metavar="N",
        help=f"Concurrent batches (default: {DEFAULT_MAX_CONCURRENCY}).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override LLM_MODEL for this run.",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=FIXTURE_PATH,
        help="Golden fixture path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Also print machine-readable metrics.",
    )
    args = parser.parse_args(argv)

    overall, dev, held_out, summary = asyncio.run(
        run_live(
            batch_size=args.batch_size,
            max_concurrency=args.max_concurrency,
            model=args.model,
            fixture_path=args.fixture,
        )
    )
    print(f"Model: {summary['model']}")
    print(
        f"Golden items: {summary['items']} "
        f"(dev={summary['dev_items']}, held_out={summary['held_out_items']})"
    )
    for label, metrics in (
        ("Overall", overall),
        ("Dev", dev),
        ("Held-out", held_out),
    ):
        print(f"\n=== {label} ===")
        print(format_metrics(metrics))
    if summary["failures"]:
        print(f"\nFailures: {summary['failures']} {summary['error_types']}")
    if args.json:
        print(
            json.dumps(
                {
                    **summary,
                    "metrics": overall.to_dict(),
                    "splits": {
                        "dev": dev.to_dict(),
                        "held_out": held_out.to_dict(),
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
