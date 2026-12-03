"""Golden-set loading and scoring for the LLM sentiment extractor.

The scoring code is pure: it takes golden labels and extracted signals and
returns an :class:`EvalMetrics`. That keeps the live runner thin and lets the
offline test suite exercise every metric without touching the network.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..time_utils import ensure_utc
from .llm_sentiment import (
    NEUTRAL_SCORE_BAND,
    ExtractedSignal,
    ExtractionItem,
    ItemExtraction,
)

OFF_TOPIC_RELEVANCE_THRESHOLD = 0.4
_DIRECTION_LABELS = ("bullish", "bearish", "neutral")
_PREDICTED_LABELS = (*_DIRECTION_LABELS, "missing")


@dataclass(frozen=True, slots=True)
class GoldenExpectation:
    direction: str
    sentiment_score_sign: str
    is_sarcastic: bool
    off_topic: bool
    relevance_confidence_min: float
    crowd_price_level: float | None
    crowd_price_tolerance: float = 0.01


@dataclass(frozen=True, slots=True)
class GoldenItem:
    id: str
    source: str
    source_item_id: str
    symbol: str
    exchange: str
    language: str
    title: str
    body: str
    published_at: datetime
    expected: GoldenExpectation
    split: str = "dev"
    notes: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.source, self.source_item_id, self.symbol)

    def to_extraction_item(self) -> ExtractionItem:
        return ExtractionItem(
            source=self.source,
            source_item_id=self.source_item_id,
            symbol=self.symbol,
            exchange=self.exchange,
            title=self.title,
            body=self.body,
            published_at=self.published_at,
        )


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    item_count: int
    parsed_count: int
    schema_parse_rate: float
    direction_correct: int
    direction_accuracy: float
    direction_confusion: dict[str, dict[str, int]]
    sign_correct: int
    sign_accuracy: float
    sarcasm_tp: int
    sarcasm_fp: int
    sarcasm_fn: int
    sarcasm_f1: float
    off_topic_correct: int
    off_topic_accuracy: float
    price_correct: int
    price_total: int
    price_recall: float
    price_predicted: int
    price_precision: float
    price_false_positives: int
    price_false_positive_rate: float
    null_price_false_positives: int
    null_price_total: int
    price_mismatch_count: int
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float
    items_per_second: float
    finish_reasons: dict[str, int]
    misses: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_count": self.item_count,
            "parsed_count": self.parsed_count,
            "schema_parse_rate": self.schema_parse_rate,
            "direction_correct": self.direction_correct,
            "direction_accuracy": self.direction_accuracy,
            "direction_confusion": self.direction_confusion,
            "sign_correct": self.sign_correct,
            "sign_accuracy": self.sign_accuracy,
            "sarcasm": {
                "tp": self.sarcasm_tp,
                "fp": self.sarcasm_fp,
                "fn": self.sarcasm_fn,
                "f1": self.sarcasm_f1,
            },
            "off_topic_correct": self.off_topic_correct,
            "off_topic_accuracy": self.off_topic_accuracy,
            "price_correct": self.price_correct,
            "price_total": self.price_total,
            "price_recall": self.price_recall,
            "price_predicted": self.price_predicted,
            "price_precision": self.price_precision,
            "price_false_positives": self.price_false_positives,
            "price_false_positive_rate": self.price_false_positive_rate,
            "null_price_false_positives": self.null_price_false_positives,
            "null_price_total": self.null_price_total,
            "price_mismatch_count": self.price_mismatch_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_seconds": self.latency_seconds,
            "items_per_second": self.items_per_second,
            "finish_reasons": self.finish_reasons,
            "misses": list(self.misses),
        }


def _required(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{where}: missing required key {key!r}")
    return mapping[key]


def load_golden_items(path: Path | str) -> tuple[GoldenItem, ...]:
    """Load and validate a golden fixture file."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_items = _required(payload, "items", "golden fixture")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("golden fixture: 'items' must be a non-empty list")

    items: list[GoldenItem] = []
    ids: set[str] = set()
    keys: set[tuple[str, str, str]] = set()
    for index, raw in enumerate(raw_items):
        where = f"golden item #{index}"
        if not isinstance(raw, dict):
            raise ValueError(f"{where}: expected an object")
        expected_raw = _required(raw, "expected", where)
        if not isinstance(expected_raw, dict):
            raise ValueError(f"{where}: 'expected' must be an object")
        expected = GoldenExpectation(
            direction=_required(expected_raw, "direction", f"{where}.expected"),
            sentiment_score_sign=_required(
                expected_raw, "sentiment_score_sign", f"{where}.expected"
            ),
            is_sarcastic=bool(
                _required(expected_raw, "is_sarcastic", f"{where}.expected")
            ),
            off_topic=bool(_required(expected_raw, "off_topic", f"{where}.expected")),
            relevance_confidence_min=float(
                _required(expected_raw, "relevance_confidence_min", f"{where}.expected")
            ),
            crowd_price_level=expected_raw.get("crowd_price_level"),
            crowd_price_tolerance=float(
                expected_raw.get("crowd_price_tolerance", 0.01)
            ),
        )
        if expected.direction not in {"bullish", "bearish", "neutral"}:
            raise ValueError(f"{where}: invalid direction {expected.direction!r}")
        if expected.sentiment_score_sign not in {"positive", "negative", "zero"}:
            raise ValueError(
                f"{where}: invalid sentiment_score_sign "
                f"{expected.sentiment_score_sign!r}"
            )
        if expected.crowd_price_level is not None:
            expected = GoldenExpectation(
                direction=expected.direction,
                sentiment_score_sign=expected.sentiment_score_sign,
                is_sarcastic=expected.is_sarcastic,
                off_topic=expected.off_topic,
                relevance_confidence_min=expected.relevance_confidence_min,
                crowd_price_level=float(expected.crowd_price_level),
                crowd_price_tolerance=expected.crowd_price_tolerance,
            )

        split = str(raw.get("split", "dev"))
        if split not in {"dev", "held_out"}:
            raise ValueError(
                f"{where}: invalid split {split!r}; expected 'dev' or 'held_out'"
            )

        item = GoldenItem(
            id=str(_required(raw, "id", where)),
            source=str(_required(raw, "source", where)),
            source_item_id=str(_required(raw, "source_item_id", where)),
            symbol=str(_required(raw, "symbol", where)),
            exchange=str(_required(raw, "exchange", where)),
            language=str(raw.get("language", "")),
            title=str(raw.get("title") or ""),
            body=str(raw.get("body") or ""),
            published_at=ensure_utc(_required(raw, "published_at", where)),
            expected=expected,
            split=split,
            notes=str(raw.get("notes", "")),
        )
        if item.id in ids:
            raise ValueError(f"{where}: duplicate id {item.id!r}")
        if item.key in keys:
            raise ValueError(f"{where}: duplicate (source, item_id, symbol) {item.key!r}")
        ids.add(item.id)
        keys.add(item.key)
        items.append(item)

    return tuple(items)


def _score_matches_expected_sign(score: float, expected_sign: str) -> bool:
    """Check ``sentiment_score`` directly against the expected sign band.

    The score itself is tested, not a sign derived from ``predicted_direction``:
    ``positive`` requires ``score > 0.0``, ``negative`` requires ``score < 0.0``,
    and ``zero`` requires ``abs(score) <= NEUTRAL_SCORE_BAND``. That keeps a
    valid small bullish score such as ``0.15`` matching ``positive`` and a
    neutral ``0.05`` matching ``zero`` without letting a mislabeled direction
    hide a contradictory score.
    """

    if expected_sign == "positive":
        return score > 0.0
    if expected_sign == "negative":
        return score < 0.0
    return abs(score) <= NEUTRAL_SCORE_BAND


def _price_matches(actual: float, expected: float, tolerance: float) -> bool:
    return abs(actual - expected) <= max(tolerance, abs(expected) * 1e-6)


def score_predictions(
    items: tuple[GoldenItem, ...] | list[GoldenItem],
    signals: tuple[ExtractedSignal, ...] | list[ExtractedSignal],
    *,
    off_topic_threshold: float = OFF_TOPIC_RELEVANCE_THRESHOLD,
    latency_seconds: float = 0.0,
    finish_reasons: dict[str, int] | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> EvalMetrics:
    """Compare extracted signals with golden labels and aggregate metrics.

    When ``prompt_tokens`` / ``completion_tokens`` are supplied they override
    the per-signal sum, so a live run can report the exact totals billed across
    every API call (including truncated or filtered calls with no signal).
    """

    by_key: dict[tuple[str, str, str], ExtractedSignal] = {}
    for signal in signals:
        by_key.setdefault(signal.item.key, signal)

    parsed_count = 0
    direction_correct = 0
    direction_confusion = {
        expected: {predicted: 0 for predicted in _PREDICTED_LABELS}
        for expected in _DIRECTION_LABELS
    }
    sign_correct = 0
    sarcasm_tp = sarcasm_fp = sarcasm_fn = 0
    off_topic_correct = 0
    price_correct = 0
    price_total = 0
    price_predicted = 0
    price_mismatch_count = 0
    null_price_total = 0
    null_price_false_positives = 0
    signal_prompt_tokens = 0
    signal_completion_tokens = 0
    misses: list[str] = []

    for item in items:
        signal = by_key.get(item.key)
        expected = item.expected
        if signal is None:
            misses.append(f"{item.id}: missing extraction")
            direction_confusion[expected.direction]["missing"] += 1
            if expected.is_sarcastic:
                sarcasm_fn += 1
            if expected.crowd_price_level is not None:
                price_total += 1
            else:
                null_price_total += 1
            continue

        parsed_count += 1
        extraction: ItemExtraction = signal.extraction
        signal_prompt_tokens += signal.prompt_tokens
        signal_completion_tokens += signal.completion_tokens
        direction_confusion[expected.direction][extraction.direction] += 1

        if extraction.direction == expected.direction:
            direction_correct += 1
        else:
            misses.append(
                f"{item.id}: direction expected={expected.direction} "
                f"predicted={extraction.direction}"
            )

        if _score_matches_expected_sign(
            extraction.sentiment_score, expected.sentiment_score_sign
        ):
            sign_correct += 1
        else:
            misses.append(
                f"{item.id}: sign expected={expected.sentiment_score_sign} "
                f"score={extraction.sentiment_score:+.2f}"
            )

        if expected.is_sarcastic and extraction.is_sarcastic:
            sarcasm_tp += 1
        elif extraction.is_sarcastic:
            sarcasm_fp += 1
            misses.append(f"{item.id}: sarcasm predicted=true expected=false")
        elif expected.is_sarcastic:
            sarcasm_fn += 1
            misses.append(f"{item.id}: sarcasm predicted=false expected=true")

        if expected.off_topic:
            rejected = (
                extraction.relevance_confidence < off_topic_threshold
                and extraction.direction == "neutral"
            )
            if rejected:
                off_topic_correct += 1
            else:
                misses.append(
                    f"{item.id}: off-topic expected=reject "
                    f"predicted=relevant({extraction.relevance_confidence:.2f}) "
                    f"{extraction.direction}"
                )
        else:
            if extraction.relevance_confidence >= expected.relevance_confidence_min:
                off_topic_correct += 1
            else:
                misses.append(
                    f"{item.id}: on-topic expected=relevant "
                    f"predicted=rejected({extraction.relevance_confidence:.2f} "
                    f"< {expected.relevance_confidence_min:.2f})"
                )

        predicted_price = extraction.crowd_price_level
        if expected.crowd_price_level is not None:
            price_total += 1
            if predicted_price is not None:
                price_predicted += 1
            if predicted_price is not None and _price_matches(
                predicted_price,
                expected.crowd_price_level,
                expected.crowd_price_tolerance,
            ):
                price_correct += 1
            else:
                if predicted_price is not None:
                    price_mismatch_count += 1
                misses.append(
                    f"{item.id}: price expected={expected.crowd_price_level:g} "
                    f"predicted={predicted_price!r}"
                )
        else:
            null_price_total += 1
            if predicted_price is not None:
                price_predicted += 1
                null_price_false_positives += 1
                misses.append(
                    f"{item.id}: price hallucinated={predicted_price:g} "
                    "expected=null"
                )

    item_count = len(items)
    sarcasm_denominator = 2 * sarcasm_tp + sarcasm_fp + sarcasm_fn
    return EvalMetrics(
        item_count=item_count,
        parsed_count=parsed_count,
        schema_parse_rate=parsed_count / item_count if item_count else 0.0,
        direction_correct=direction_correct,
        direction_accuracy=direction_correct / item_count if item_count else 0.0,
        direction_confusion=direction_confusion,
        sign_correct=sign_correct,
        sign_accuracy=sign_correct / item_count if item_count else 0.0,
        sarcasm_tp=sarcasm_tp,
        sarcasm_fp=sarcasm_fp,
        sarcasm_fn=sarcasm_fn,
        sarcasm_f1=(
            2 * sarcasm_tp / sarcasm_denominator if sarcasm_denominator else 0.0
        ),
        off_topic_correct=off_topic_correct,
        off_topic_accuracy=off_topic_correct / item_count if item_count else 0.0,
        price_correct=price_correct,
        price_total=price_total,
        price_recall=price_correct / price_total if price_total else 0.0,
        price_predicted=price_predicted,
        price_precision=(
            price_correct / price_predicted if price_predicted else 0.0
        ),
        price_false_positives=price_mismatch_count + null_price_false_positives,
        price_false_positive_rate=(
            null_price_false_positives / null_price_total
            if null_price_total
            else 0.0
        ),
        null_price_false_positives=null_price_false_positives,
        null_price_total=null_price_total,
        price_mismatch_count=price_mismatch_count,
        prompt_tokens=(
            prompt_tokens if prompt_tokens is not None else signal_prompt_tokens
        ),
        completion_tokens=(
            completion_tokens
            if completion_tokens is not None
            else signal_completion_tokens
        ),
        latency_seconds=latency_seconds,
        items_per_second=(
            item_count / latency_seconds if latency_seconds > 0 else 0.0
        ),
        finish_reasons=dict(finish_reasons or {}),
        misses=tuple(misses),
    )


def format_metrics(metrics: EvalMetrics) -> str:
    """Render a compact, human-readable eval report."""

    def pct(value: float) -> str:
        return f"{value * 100:.1f}%"

    lines = [
        (
            f"Golden eval: {metrics.item_count} items, {metrics.parsed_count} parsed "
            f"(schema parse rate {pct(metrics.schema_parse_rate)})"
        ),
        (
            f"Direction accuracy: {metrics.direction_correct}/{metrics.item_count} "
            f"({pct(metrics.direction_accuracy)})"
        ),
        "Direction confusion (expected -> predicted):",
        *(
            "  "
            + expected
            + ": "
            + " ".join(
                f"{predicted}={count}"
                for predicted, count in metrics.direction_confusion[expected].items()
            )
            for expected in _DIRECTION_LABELS
        ),
        (
            f"Sentiment sign accuracy: {metrics.sign_correct}/{metrics.item_count} "
            f"({pct(metrics.sign_accuracy)})"
        ),
        (
            f"Sarcasm F1: {metrics.sarcasm_f1:.3f} "
            f"(TP={metrics.sarcasm_tp} FP={metrics.sarcasm_fp} "
            f"FN={metrics.sarcasm_fn})"
        ),
        (
            f"Off-topic rejection accuracy: {metrics.off_topic_correct}/"
            f"{metrics.item_count} ({pct(metrics.off_topic_accuracy)})"
        ),
        (
            f"Crowd price recall: {metrics.price_correct}/{metrics.price_total} "
            f"({pct(metrics.price_recall)})"
        ),
        (
            f"Crowd price precision: {metrics.price_correct}/"
            f"{metrics.price_predicted} ({pct(metrics.price_precision)}); "
            f"null-expected hallucinations="
            f"{metrics.null_price_false_positives}/"
            f"{metrics.null_price_total} "
            f"({pct(metrics.price_false_positive_rate)}); "
            f"wrong non-null prices={metrics.price_mismatch_count}/"
            f"{metrics.price_total}"
        ),
        (
            f"Tokens: prompt={metrics.prompt_tokens} "
            f"completion={metrics.completion_tokens} "
            f"total={metrics.prompt_tokens + metrics.completion_tokens}"
        ),
        (
            f"Latency: {metrics.latency_seconds:.2f}s "
            f"({metrics.items_per_second:.2f} items/s)"
        ),
    ]
    if metrics.finish_reasons:
        rendered = ", ".join(
            f"{reason}={count}"
            for reason, count in sorted(metrics.finish_reasons.items())
        )
        lines.append(f"Finish reasons: {rendered}")
    if metrics.misses:
        lines.append("Misses:")
        lines.extend(f"  - {miss}" for miss in metrics.misses)
    else:
        lines.append("Misses: none")
    return "\n".join(lines)
