"""Shared formatting, sanitization, and SVG chart primitives for HTML reports.

Both visual themes (``bento`` and ``editorial``) share one tested set of HTML
escaping, URL validation, SVG trajectory plotting, and metric-table builders so
numbers, causal disclosures, and XSS safeguards stay identical across layouts.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .data import METRIC_KEYS, METRIC_SCOPES, _safe_url

STAGE_LABELS: dict[str, str] = {
    "price_tech": "1 · Price / Tech",
    "sr_enhanced": "2 · S/R Enhanced",
    "sentiment": "3 · Sentiment",
    "interaction": "4 · Interaction",
}

SCOPE_LABELS: dict[str, str] = {
    "pooled": "Pooled (10 tickers)",
    "HKEX": "HKEX (5 tickers)",
    "KRX": "KRX (5 tickers)",
}

METRIC_LABELS: dict[str, str] = {
    "rmse": "RMSE",
    "zero_baseline_rmse": "0-RMSE",
    "price_mape_pct": "Price MAPE",
    "zero_baseline_mape_pct": "0-MAPE",
    "directional_accuracy": "Dir.",
    "spearman_ic": "IC",
    "spearman_pvalue": "IC p",
    "gross_sharpe": "Gross SR",
    "net_sharpe": "Net SR",
    "total_net_return": "Net Ret",
    "hit_rate": "Hit",
    "max_drawdown": "Max DD",
    "avg_turnover": "Turn.",
    "annualization_factor": "Ann.",
}

PERCENT_METRICS = frozenset(
    {
        "directional_accuracy",
        "total_net_return",
        "hit_rate",
        "max_drawdown",
        "avg_turnover",
    }
)


@dataclass(frozen=True)
class ChartTheme:
    """Color tokens passed to shared SVG and table components."""

    plot_bg: str
    grid: str
    axis_ink: str
    axis_muted: str
    line: str
    envelope: str
    support: str
    resistance: str
    forecast: str
    interval: str
    crowd: str
    actual_ok: str
    actual_miss: str
    dot_stroke: str
    track_bg: str
    bar_fill: str
    bar_highlight: str
    sent_bull: str
    sent_bear: str
    sent_neutral: str
    card_row_highlight: str


_ICONS: dict[str, str] = {
    "grid": (
        '<rect x="3" y="3" width="7" height="7" rx="1.5"/>'
        '<rect x="14" y="3" width="7" height="7" rx="1.5"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1.5"/>'
        '<rect x="14" y="14" width="7" height="7" rx="1.5"/>'
    ),
    "chart": (
        '<path d="M4 19h16"/>'
        '<path d="M7 15v-4"/><path d="M12 15V7"/><path d="M17 15v-6"/>'
    ),
    "pulse": '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
    "shield": (
        '<path d="M12 3l7 3v6c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V6l7-3z"/>'
        '<path d="M9.5 12l1.8 1.8 3.4-3.6"/>'
    ),
    "layers": (
        '<path d="M12 3l9 4.5-9 4.5-9-4.5L12 3z"/>'
        '<path d="M3 12l9 4.5 9-4.5"/><path d="M3 16.5L12 21l9-4.5"/>'
    ),
    "check": '<path d="M5 12.5l4.2 4.2L19 7"/>',
    "alert": (
        '<path d="M12 9v4"/><path d="M12 17h.01"/>'
        '<path d="M10.3 4.3L2.8 17.5A1.7 1.7 0 004.3 20h15.4a1.7 1.7 0 001.5-2.5L13.7 4.3a1.9 1.9 0 00-3.4 0z"/>'
    ),
    "brief": (
        '<rect x="4" y="3" width="16" height="18" rx="2"/>'
        '<path d="M8 8h8"/><path d="M8 12h8"/><path d="M8 16h5"/>'
    ),
}


def icon_svg(name: str, *, size: int = 16, cls: str = "ico") -> str:
    """Return an inline geometric SVG icon with zero external font dependencies."""
    paths = _ICONS.get(name, _ICONS["pulse"])
    return (
        f'<svg class="{esc(cls)}" width="{size}" height="{size}" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths}</svg>'
    )


def esc(value: Any) -> str:
    """HTML-escape any dynamic string safely."""
    return html.escape("" if value is None else str(value), quote=True)


def fmt_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value):,.{digits}f}"


def fmt_price(value: Any) -> str:
    if value is None:
        return "—"
    number = float(value)
    if abs(number) >= 10_000:
        return f"{number:,.0f}"
    if abs(number) >= 1000:
        return f"{number:,.1f}"
    if abs(number) >= 10:
        return f"{number:,.2f}"
    return f"{number:,.3f}"


def fmt_percent(value: Any, digits: int = 1, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    pct = float(value) * 100.0
    if signed:
        return f"{pct:+,.{digits}f}%"
    return f"{pct:,.{digits}f}%"


def fmt_metric(key: str, value: Any) -> str:
    if value is None:
        return "—"
    if key in ("price_mape_pct", "zero_baseline_mape_pct"):
        return f"{float(value):.2f}%"
    if key in PERCENT_METRICS:
        return fmt_percent(value)
    if key in ("spearman_ic", "spearman_pvalue"):
        return fmt_number(value, 3)
    if key in ("rmse", "zero_baseline_rmse"):
        return fmt_number(value, 5)
    if key == "annualization_factor":
        return fmt_number(value, 1)
    return fmt_number(value, 2)


def fmt_utc(value: str | None) -> str:
    if not value:
        return "—"
    stamp = datetime.fromisoformat(value).astimezone(timezone.utc)
    return stamp.strftime("%Y-%m-%d %H:%MZ")


def fmt_target_window(open_value: str | None, close_value: str | None) -> str:
    """Format a UTC [open, close) window without repeating an identical date."""
    if not open_value or not close_value:
        return f"{fmt_utc(open_value)} → {fmt_utc(close_value)}"
    start = datetime.fromisoformat(open_value).astimezone(timezone.utc)
    end = datetime.fromisoformat(close_value).astimezone(timezone.utc)
    if start.date() == end.date():
        return f"{start:%Y-%m-%d %H:%M}→{end:%H:%MZ}"
    return f"{start:%Y-%m-%d %H:%MZ}→{end:%Y-%m-%d %H:%MZ}"


def fmt_local_time(local_str: str | None) -> str:
    if not local_str:
        return "—"
    return str(local_str)


def status_pill(verified: bool) -> str:
    if verified:
        return '<span class="pill ok">Verified</span>'
    return '<span class="pill pending">Pending</span>'


def snippet(text: Any, limit: int = 240) -> str:
    if not text:
        return ""
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[: limit - 1]}…"


def require_field(mapping: dict[str, Any], key: str, label: str) -> Any:
    """Validate required fields in untrusted payload sub-objects before rendering."""
    if key not in mapping or mapping[key] is None:
        raise ValueError(f"{label} is missing required field {key!r}.")
    return mapping[key]


def validate_golden_for_render(golden: dict[str, Any]) -> None:
    """Enforce complete telemetry schema regardless of chosen layout theme."""
    require_field(golden, "prompt_version", "golden_eval")
    require_field(golden, "captured_on", "golden_eval")
    selected = require_field(golden, "selected_model", "golden_eval")
    require_field(selected, "model", "golden_eval.selected_model")
    dataset = require_field(golden, "dataset", "golden_eval")
    for key in ("items", "dev", "held_out"):
        require_field(dataset, key, "golden_eval.dataset")
    overall = require_field(selected, "overall", "selected_model")
    for key in ("items", "parsed", "schema_parse_rate"):
        require_field(overall, key, "selected_model.Overall")
    dev = require_field(selected, "dev", "selected_model")
    for key in (
        "items",
        "parsed",
        "schema_parse_rate",
        "direction_accuracy",
        "off_topic_accuracy",
        "price_recall",
    ):
        require_field(dev, key, "selected_model.Dev")
    held = require_field(selected, "held_out", "selected_model")
    for key in (
        "items",
        "parsed",
        "schema_parse_rate",
        "direction_accuracy",
        "off_topic_accuracy",
    ):
        require_field(held, key, "selected_model.Held-out")
    comparison = require_field(golden, "model_comparison", "golden_eval")
    for index, entry in enumerate(comparison):
        require_field(entry, "model", f"model_comparison[{index}]")
        require_field(entry, "status", f"model_comparison[{index}]")
    gate = require_field(golden, "relevance_gate", "golden_eval")
    for key in ("rule", "rationale", "retained", "total_signals", "retained_share"):
        require_field(gate, key, "relevance_gate")
    backfill = require_field(golden, "extraction_backfill", "golden_eval")
    require_field(backfill, "counting_unit", "extraction_backfill")
    pass_1 = require_field(backfill, "pass_1", "extraction_backfill")
    for key in ("queued", "extracted", "failed", "failure_types"):
        require_field(pass_1, key, "extraction_backfill.pass_1")
    pass_2 = require_field(backfill, "pass_2", "extraction_backfill")
    for key in ("queued", "recovered", "failed", "note"):
        require_field(pass_2, key, "extraction_backfill.pass_2")
    final = require_field(backfill, "final", "extraction_backfill")
    for key in ("extracted", "extracted_share"):
        require_field(final, key, "extraction_backfill.final")
    tokens = require_field(backfill, "token_totals", "extraction_backfill")
    for key in ("prompt_tokens", "completion_tokens"):
        require_field(tokens, key, "extraction_backfill.token_totals")


def exchange_cutoff_summary(assets: list[dict[str, Any]]) -> str:
    """Format per-exchange latest bar close summary cleanly."""
    parts: list[str] = []
    for code in ("KRX", "HKEX"):
        closes = sorted({fmt_utc(a["as_of_close_utc"]) for a in assets if a["exchange"] == code})
        if closes:
            span = closes[0] if len(closes) == 1 else f"{closes[0]}..{closes[-1]}"
            parts.append(f"{code} {span}")
    return " / ".join(parts) or "—"


def source_retained_totals(live: dict[str, Any]) -> list[tuple[str, int, int]]:
    """Aggregate retained & total signals by platform source across exchanges."""
    totals: dict[str, list[int]] = {}
    for row in live.get("per_source", ()):
        src = str(row["source"])
        bucket = totals.setdefault(src, [0, 0])
        bucket[0] += int(row["relevant"])
        bucket[1] += int(row["total"])
    ordered = sorted(totals.items(), key=lambda kv: (-kv[1][0], kv[0]))
    return [(src, vals[0], vals[1]) for src, vals in ordered]


def collect_top_drivers(
    assets: list[dict[str, Any]], *, limit_per_exchange: int = 4
) -> list[dict[str, Any]]:
    """Collect highest-signal grounded citations per exchange, newest first."""
    collected: list[dict[str, Any]] = []
    for ex in ("HKEX", "KRX"):
        ex_rows: list[dict[str, Any]] = []
        for asset in assets:
            if asset["exchange"] != ex:
                continue
            sr = asset["support_resistance"]
            for c in asset["citations"]:
                ex_rows.append(
                    {
                        "exchange": ex,
                        "symbol": asset["symbol"],
                        "name_en": asset["name_en"],
                        "currency": asset["currency"],
                        "nearest_support": sr["nearest_support"],
                        "nearest_resistance": sr["nearest_resistance"],
                        **c,
                    }
                )
        ex_rows.sort(
            key=lambda item: (
                item.get("rank_score", 0.0),
                abs(float(item.get("sentiment_score", 0.0))),
            ),
            reverse=True,
        )
        # Keep diverse symbols where possible before slicing top N per exchange
        seen_symbols: set[str] = set()
        diverse: list[dict[str, Any]] = []
        remainder: list[dict[str, Any]] = []
        for row in ex_rows:
            if row["symbol"] not in seen_symbols:
                seen_symbols.add(row["symbol"])
                diverse.append(row)
            else:
                remainder.append(row)
        collected.extend((diverse + remainder)[:limit_per_exchange])

    collected.sort(key=lambda item: item.get("published_at_utc", ""), reverse=True)
    return collected


def _is_forecast_hit(forecast: dict[str, Any]) -> bool | None:
    """Return whether a verified next-bar forecast matched realized direction."""
    actual = forecast.get("actual_price_next")
    if actual is None:
        return None
    act_val = float(actual)
    cur_val = float(forecast["current_price"])
    side = str(forecast["position_side"])
    return (
        (side == "long" and act_val > cur_val)
        or (side == "short" and act_val < cur_val)
        or (side == "flat" and abs(act_val / cur_val - 1.0) < 0.005)
    )


def compute_overview_kpis(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Build the 4 executive KPI tiles dynamically from a validated report payload."""
    settlement = payload["settlement"]
    ablation = payload["ablation"]
    live = payload["telemetry"]["live"]
    total_preds = settlement["total_predictions"]
    verified_preds = settlement["verified_predictions"]
    is_settled = verified_preds > 0
    s4_settle = settlement["by_stage"]["interaction"]
    s3_settle = settlement["by_stage"]["sentiment"]
    matched_s1 = ablation["regimes"]["matched_sentiment"]["price_tech"]["metrics"]["pooled"]
    matched_s4 = ablation["regimes"]["matched_sentiment"]["interaction"]["metrics"]["pooled"]

    if is_settled:
        kpi1_val = f"{verified_preds}/{total_preds}"
        kpi1_sub = f"S4 RMSE {fmt_number(s4_settle['rmse'], 5)} vs {fmt_number(s4_settle['zero_rmse'], 5)}"
        kpi1_tone = "ok"
        kpi3_lbl = "Live 80% PI Hit"
        kpi3_val = f"{s3_settle['pi_hits']}/{s3_settle['pi_total']} · {s4_settle['pi_hits']}/{s4_settle['pi_total']}"
        kpi3_sub = f"S4 EW gross {fmt_percent(s4_settle['ew_gross_return'], 2, signed=True)}"
        kpi3_tone = "ok" if (s4_settle["ew_gross_return"] or 0.0) >= 0 else "warn"
    else:
        kpi1_val = f"0/{total_preds}"
        kpi1_sub = "Awaiting verify-predictions"
        kpi1_tone = "muted"
        kpi3_lbl = "Matched Dir. Acc"
        kpi3_val = fmt_percent(matched_s4["directional_accuracy"])
        kpi3_sub = f"vs {fmt_percent(matched_s1['directional_accuracy'])} S1 (n={matched_s4['n_rows']})"
        kpi3_tone = "ok"

    return [
        {"icon": "check", "label": "Verified Open", "value": kpi1_val, "sub": kpi1_sub, "tone": kpi1_tone},
        {
            "icon": "chart",
            "label": "Matched OOS MAPE",
            "value": fmt_metric("price_mape_pct", matched_s4["price_mape_pct"]),
            "sub": f"vs {fmt_metric('price_mape_pct', matched_s1['price_mape_pct'])} S1 (n={matched_s4['n_rows']})",
            "tone": "ok",
        },
        {"icon": "pulse", "label": kpi3_lbl, "value": kpi3_val, "sub": kpi3_sub, "tone": kpi3_tone},
        {
            "icon": "shield",
            "label": "Gated Signals",
            "value": f"{live['relevant_signals']:,} / {live['total_signals']:,}",
            "sub": f"{fmt_percent(live['relevant_share'])} rel ≥ 0.5",
            "tone": "muted",
        },
    ]


def svg_price_chart(asset: dict[str, Any], theme: ChartTheme) -> str:
    """Render 40-bar intraday price trajectory, S/R bands, n+1 forecast & verified actual."""
    bars = asset["bars"]
    summary = asset["support_resistance"]
    forecast = asset["predictions"]["interaction"]
    crowd = asset.get("crowd_price_level")
    actual = forecast.get("actual_price_next")

    width, height = 760.0, 290.0
    left, right, top, bottom = 68.0, 128.0, 18.0, 38.0
    plot_width = width - left - right
    plot_height = height - top - bottom
    slots = len(bars) + 1

    low = min(bar["low"] for bar in bars)
    high = max(bar["high"] for bar in bars)
    candidates = [
        summary["nearest_support"],
        summary["nearest_resistance"],
        forecast["pred_price_next"],
        forecast["pred_lower"],
        forecast["pred_upper"],
        crowd,
        actual,
    ]
    finite = [float(value) for value in candidates if value is not None]
    if finite:
        low = min(low, *finite)
        high = max(high, *finite)
    span = high - low
    padding = span * 0.08 if span > 0 else max(abs(high) * 0.01, 1e-6)
    low -= padding
    high += padding
    if high <= low:
        high = low + max(abs(low) * 0.01, 1e-6)

    def x_at(index: int) -> float:
        return left + plot_width * (index / (slots - 1))

    def y_at(value: float) -> float:
        raw_y = top + plot_height * (1.0 - (value - low) / (high - low))
        return max(top, min(top + plot_height, raw_y))

    parts: list[str] = [
        f'<svg class="chart" viewBox="0 0 {width:.0f} {height:.0f}" '
        'role="img" xmlns="http://www.w3.org/2000/svg" '
        f'aria-label="{esc(asset["symbol"])} 40-bar trajectory with '
        'support, resistance and forecast interval">'
    ]

    for step in range(5):
        value = low + (high - low) * step / 4.0
        y = y_at(value)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_width:.1f}" '
            f'y2="{y:.1f}" stroke="{theme.grid}" stroke-dasharray="4 4" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 3.5:.1f}" fill="{theme.axis_muted}" '
            f'font-size="10" text-anchor="end" '
            f'font-family="ui-monospace,monospace">{esc(fmt_price(value))}</text>'
        )

    high_points = " ".join(
        f"{x_at(index):.1f},{y_at(bar['high']):.1f}" for index, bar in enumerate(bars)
    )
    low_points = " ".join(
        f"{x_at(index):.1f},{y_at(bar['low']):.1f}"
        for index, bar in reversed(list(enumerate(bars)))
    )
    parts.append(
        f'<polygon points="{high_points} {low_points}" fill="{theme.envelope}" '
        'fill-opacity="0.18" stroke="none" />'
    )

    close_points = " ".join(
        f"{x_at(index):.1f},{y_at(bar['close']):.1f}" for index, bar in enumerate(bars)
    )
    parts.append(
        f'<polyline points="{close_points}" fill="none" stroke="{theme.line}" '
        'stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />'
    )

    # Track right-hand label Y coordinates to avoid collisions between S1/R1/Actual
    placed_label_ys: list[float] = []

    def place_right_label_y(target_y: float) -> float:
        low_bound, high_bound = top + 8.0, top + plot_height - 4.0
        base = max(low_bound, min(high_bound, target_y))
        candidates = [base]
        for prev_y in placed_label_ys:
            candidates.extend((prev_y + 13.5, prev_y - 13.5))
        for cand in sorted(
            (max(low_bound, min(high_bound, c)) for c in candidates),
            key=lambda c: abs(c - base),
        ):
            if all(abs(cand - prev_y) >= 13.0 for prev_y in placed_label_ys):
                placed_label_ys.append(cand)
                return cand
        placed_label_ys.append(base)
        return base

    def dashed_level(value: float | None, colour: str, label: str) -> None:
        if value is None:
            return
        y = y_at(float(value))
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_width:.1f}" '
            f'y2="{y:.1f}" stroke="{colour}" stroke-width="1.3" '
            'stroke-dasharray="5 4" />'
        )
        ly = place_right_label_y(y)
        parts.append(
            f'<text x="{left + plot_width + 7:.1f}" y="{ly + 3.5:.1f}" '
            f'fill="{colour}" font-size="10" font-weight="600" '
            f'font-family="ui-monospace,monospace">{esc(label)} {esc(fmt_price(value))}</text>'
        )

    dashed_level(summary["nearest_resistance"], theme.resistance, "R1")
    dashed_level(summary["nearest_support"], theme.support, "S1")

    if crowd is not None:
        y = y_at(float(crowd))
        x = x_at(len(bars) - 1)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{y:.1f}" '
            f'stroke="{theme.crowd}" stroke-width="1.1" stroke-dasharray="2 4" />'
        )
        parts.append(
            f'<path d="M {x:.1f} {y - 4.5:.1f} L {x + 4.5:.1f} {y:.1f} '
            f'L {x:.1f} {y + 4.5:.1f} L {x - 4.5:.1f} {y:.1f} Z" '
            f'fill="{theme.crowd}" />'
        )
        parts.append(
            f'<text x="{x - 8:.1f}" y="{max(top + 10.0, y - 7):.1f}" fill="{theme.crowd}" '
            'font-size="9.5" text-anchor="end" font-weight="600" '
            f'font-family="ui-monospace,monospace">crowd {esc(fmt_price(crowd))}</text>'
        )

    forecast_x = x_at(len(bars))
    if forecast["pred_lower"] is not None and forecast["pred_upper"] is not None:
        upper_y = y_at(float(forecast["pred_upper"]))
        lower_y = y_at(float(forecast["pred_lower"]))
        parts.append(
            f'<rect x="{forecast_x - 8:.1f}" y="{upper_y:.1f}" width="16" '
            f'height="{max(lower_y - upper_y, 2.0):.1f}" fill="{theme.interval}" '
            f'fill-opacity="0.22" stroke="{theme.interval}" stroke-opacity="0.72" '
            'stroke-width="1.2" rx="3" />'
        )
    last_close = bars[-1]["close"]
    pred_y = y_at(float(forecast["pred_price_next"]))
    parts.append(
        f'<line x1="{x_at(len(bars) - 1):.1f}" y1="{y_at(last_close):.1f}" '
        f'x2="{forecast_x:.1f}" y2="{pred_y:.1f}" '
        f'stroke="{theme.forecast}" stroke-width="1.5" stroke-dasharray="3 3" />'
    )
    parts.append(
        f'<circle cx="{forecast_x:.1f}" cy="{pred_y:.1f}" '
        f'r="4.2" fill="{theme.forecast}" stroke="{theme.dot_stroke}" stroke-width="1.5" />'
    )

    hit = _is_forecast_hit(forecast)
    if actual is not None and hit is not None:
        act_val = float(actual)
        act_y = y_at(act_val)
        act_colour = theme.actual_ok if hit else theme.actual_miss
        parts.append(
            f'<line x1="{x_at(len(bars) - 1):.1f}" y1="{y_at(last_close):.1f}" '
            f'x2="{forecast_x:.1f}" y2="{act_y:.1f}" '
            f'stroke="{act_colour}" stroke-width="1.6" />'
        )
        parts.append(
            f'<path d="M {forecast_x:.1f} {act_y - 5.0:.1f} L {forecast_x + 5.0:.1f} {act_y:.1f} '
            f'L {forecast_x:.1f} {act_y + 5.0:.1f} L {forecast_x - 5.0:.1f} {act_y:.1f} Z" '
            f'fill="{act_colour}" stroke="{theme.dot_stroke}" stroke-width="1.2" />'
        )
        ay = place_right_label_y(act_y)
        parts.append(
            f'<text x="{left + plot_width + 7:.1f}" y="{ay + 3.5:.1f}" '
            f'fill="{act_colour}" font-size="10" font-weight="700" '
            f'font-family="ui-monospace,monospace">ACT {esc(fmt_price(act_val))}</text>'
        )

    parts.append(
        f'<text x="{forecast_x:.1f}" y="{top - 4:.1f}" fill="{theme.forecast}" '
        'font-size="9.5" text-anchor="middle" font-weight="600" '
        'font-family="ui-monospace,monospace">n+1</text>'
    )
    parts.append(
        f'<line x1="{left:.1f}" y1="{top + plot_height:.1f}" '
        f'x2="{left + plot_width:.1f}" y2="{top + plot_height:.1f}" '
        f'stroke="{theme.grid}" stroke-width="1" />'
    )
    first_label = fmt_utc(bars[0]["bar_end_utc"])[:16] + "Z"
    last_label = fmt_utc(bars[-1]["bar_end_utc"])[:16] + "Z"
    parts.append(
        f'<text x="{left:.1f}" y="{top + plot_height + 16:.1f}" fill="{theme.axis_muted}" '
        f'font-size="10" font-family="ui-monospace,monospace">{esc(first_label)}</text>'
    )
    parts.append(
        f'<text x="{left + plot_width:.1f}" y="{top + plot_height + 16:.1f}" '
        f'fill="{theme.axis_muted}" font-size="10" text-anchor="end" '
        f'font-family="ui-monospace,monospace">{esc(last_label)}</text>'
    )
    parts.append(
        f'<text x="{(left + left + plot_width) / 2:.1f}" '
        f'y="{height - 5:.1f}" fill="{theme.axis_muted}" font-size="9.5" '
        'text-anchor="middle" font-family="ui-monospace,monospace">'
        f"closes through {esc(fmt_utc(asset['as_of_close_utc']))} · "
        f"last {len(bars)} × 1h bars</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def svg_exchange_leaderboard(
    exchange_code: str, assets: list[dict[str, Any]], theme: ChartTheme
) -> str:
    """Horizontal mentions & weighted sentiment consensus chart for one exchange."""
    if not assets:
        return ""
    width = 560.0
    row_height = 28.0
    height = row_height * len(assets) + 32.0
    label_x = 4.0
    mentions_x = 112.0
    mentions_w = 132.0
    sent_mid = 368.0
    sent_half = 76.0
    max_mentions = (
        max(int(asset["social_summary"]["relevant_social_signals"]) for asset in assets)
        or 1
    )
    parts = [
        f'<svg class="chart" viewBox="0 0 {width:.0f} {height:.0f}" '
        'role="img" xmlns="http://www.w3.org/2000/svg" '
        f'aria-label="{esc(exchange_code)} tickers ranked by social mentions and sentiment">',
        f'<text x="{mentions_x:.1f}" y="13" fill="{theme.axis_muted}" font-size="9.5" '
        'font-weight="600" font-family="ui-monospace,monospace">SOCIAL (REL/RAW)</text>',
        f'<text x="{sent_mid:.1f}" y="13" fill="{theme.axis_muted}" font-size="9.5" '
        'font-weight="600" text-anchor="middle" font-family="ui-monospace,monospace">'
        "WEIGHTED SENT. (-1..+1)</text>",
        f'<line x1="{sent_mid:.1f}" y1="19" x2="{sent_mid:.1f}" '
        f'y2="{height - 4:.1f}" stroke="{theme.grid}" stroke-width="1" />',
    ]
    for index, asset in enumerate(assets):
        y = 22.0 + index * row_height
        social = asset["social_summary"]
        rel_cnt = int(social["relevant_social_signals"])
        raw_cnt = int(social["raw_social_posts"])
        score = social["weighted_sentiment_score"]
        sent_dir = social["sentiment_direction"]
        colour = {"bullish": theme.sent_bull, "bearish": theme.sent_bear}.get(
            sent_dir, theme.sent_neutral
        )
        bar_len = max((rel_cnt / max_mentions) * mentions_w, 3.0 if rel_cnt else 0.0)
        parts.append(
            f'<text x="{label_x:.1f}" y="{y + 13.5:.1f}" fill="{theme.axis_ink}" '
            f'font-size="10.5" font-weight="600" font-family="ui-monospace,monospace">'
            f'#{int(asset["exchange_rank"])} {esc(asset["symbol"])}</text>'
        )
        parts.append(
            f'<rect x="{mentions_x:.1f}" y="{y + 3:.1f}" width="{mentions_w:.1f}" '
            f'height="13" fill="{theme.track_bg}" rx="4" />'
        )
        if bar_len > 0:
            parts.append(
                f'<rect x="{mentions_x:.1f}" y="{y + 3:.1f}" width="{bar_len:.2f}" '
                f'height="13" fill="{theme.bar_highlight}" rx="4" />'
            )
        parts.append(
            f'<text x="{mentions_x + mentions_w + 6:.1f}" y="{y + 13.5:.1f}" '
            f'fill="{theme.axis_ink}" font-size="10" font-family="ui-monospace,monospace">'
            f"{rel_cnt}/{raw_cnt}</text>"
        )
        parts.append(
            f'<rect x="{sent_mid - sent_half:.1f}" y="{y + 3:.1f}" '
            f'width="{sent_half * 2:.1f}" height="13" fill="{theme.track_bg}" rx="4" />'
        )
        if score is not None:
            clamped = max(-1.0, min(1.0, float(score)))
            mag = max(abs(clamped) * sent_half, 2.0 if clamped != 0 else 0.0)
            rx = sent_mid if clamped >= 0 else sent_mid - mag
            if mag > 0:
                parts.append(
                    f'<rect x="{rx:.2f}" y="{y + 3:.1f}" width="{mag:.2f}" '
                    f'height="13" fill="{colour}" rx="3" />'
                )
            sent_label = f"{score:+.3f} {sent_dir}"
        else:
            sent_label = "— neutral"
        parts.append(
            f'<text x="{sent_mid + sent_half + 7:.1f}" y="{y + 13.5:.1f}" '
            f'fill="{colour}" font-size="10" font-weight="600" '
            f'font-family="ui-monospace,monospace">{esc(sent_label)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_feature_importance(
    items: list[tuple[str, float]], theme: ChartTheme, *, compact: bool = False
) -> str:
    """Horizontal bar SVG of top Stage-4 LightGBM split-gain shares."""
    if not items:
        return '<p class="sub">No feature importances available.</p>'
    width = 390.0 if compact else 680.0
    row_height = 24.0 if compact else 25.0
    label_width = 182.0 if compact else 208.0
    bar_width = width - label_width - 58.0
    font_sz = 10.5 if compact else 11.0
    height = row_height * len(items) + 10.0
    maximum = max(value for _, value in items) or 1.0
    parts = [
        f'<svg class="chart" viewBox="0 0 {width:.0f} {height:.0f}" '
        'role="img" xmlns="http://www.w3.org/2000/svg" '
        'aria-label="Top interaction-stage feature importances">'
    ]
    for index, (name, value) in enumerate(items):
        y = 6.0 + index * row_height
        length = max((value / maximum) * bar_width, 2.0)
        fill = theme.bar_highlight if index == 0 else theme.bar_fill
        parts.append(
            f'<text x="0" y="{y + 12.5:.1f}" fill="{theme.axis_ink}" font-size="{font_sz}" '
            f'font-family="ui-monospace,monospace">{esc(name)}</text>'
        )
        parts.append(
            f'<rect x="{label_width:.1f}" y="{y + 2:.1f}" width="{bar_width:.1f}" '
            f'height="13" fill="{theme.track_bg}" rx="4" />'
        )
        parts.append(
            f'<rect x="{label_width:.1f}" y="{y + 2:.1f}" width="{length:.2f}" '
            f'height="13" fill="{fill}" rx="4" />'
        )
        parts.append(
            f'<text x="{label_width + bar_width + 6:.1f}" y="{y + 12.5:.1f}" '
            f'fill="{theme.axis_muted}" font-size="10" font-weight="600" '
            f'font-family="ui-monospace,monospace">{value * 100:.2f}%</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def render_price_legend(
    theme: ChartTheme, *, actual_hit: bool | None = None
) -> str:
    """Render legend swatches matching the exact colors and shapes in svg_price_chart."""
    actual_item = ""
    if actual_hit is not None:
        act_colour = theme.actual_ok if actual_hit else theme.actual_miss
        actual_item = (
            f'<span><i style="background:{act_colour};transform:rotate(45deg);'
            'width:8px;height:8px;border-radius:1px"></i>verified actual</span>'
        )
    return (
        '<div class="legend">'
        f'<span><i style="background:{theme.line};height:2.5px;width:13px;border-radius:1px;vertical-align:3px"></i>1h close</span>'
        f'<span><i style="background:{theme.envelope};opacity:.26"></i>bar range</span>'
        f'<span><i style="background:none;border-top:2px dashed {theme.support};width:14px;height:0;vertical-align:3px;border-radius:0"></i>S1 support</span>'
        f'<span><i style="background:none;border-top:2px dashed {theme.resistance};width:14px;height:0;vertical-align:3px;border-radius:0"></i>R1 resistance</span>'
        f'<span><i style="background:{theme.interval}38;border:1.5px solid {theme.interval};border-radius:2px"></i>80% PI</span>'
        f'<span><i style="background:{theme.forecast};border-radius:50%"></i>n+1</span>'
        f'<span><i style="background:{theme.crowd};transform:rotate(45deg);width:8px;height:8px;border-radius:1px"></i>crowd target</span>'
        f"{actual_item}</div>"
    )


def render_citations(asset: dict[str, Any]) -> str:
    citations = asset["citations"]
    if not citations:
        return (
            '<p class="sub">No ticker-relevant signals with '
            "relevance_confidence ≥ 0.5 published at or before the cutoff.</p>"
        )
    items: list[str] = []
    for citation in citations:
        direction = citation["direction"]
        direction_class = {"bullish": "dir-bullish", "bearish": "dir-bearish"}.get(
            direction, "dir-neutral"
        )
        headline = citation["title"] or "(untitled)"
        safe_href = _safe_url(citation.get("url"))
        if safe_href:
            headline_html = (
                f'<a href="{esc(safe_href)}" rel="noopener noreferrer" '
                f'target="_blank">{esc(headline)}</a>'
            )
        else:
            headline_html = esc(headline)
        flags = [
            f'<span class="src">{esc(citation["source"])}</span>',
            f'<span class="mono">UTC {esc(fmt_utc(citation["published_at_utc"]))}</span>',
            f'<span class="mono">{esc(citation["published_at_local"])}</span>',
            f'<span class="{direction_class}">{esc(direction)}</span>',
            f'<span class="mono">sent {citation["sentiment_score"]:+.2f}</span>',
            f'<span class="mono">conv {citation["conviction"]:.2f}</span>',
            f'<span class="mono">rel {citation["relevance_confidence"]:.2f}</span>',
        ]
        if citation["is_sarcastic"]:
            flags.append('<span class="pill pending">sarcastic</span>')
        if citation["crowd_price_level"] is not None:
            flags.append(
                f'<span class="mono">crowd {esc(fmt_price(citation["crowd_price_level"]))}</span>'
            )
        origin = citation["origin"]
        if origin:
            flags.append(f"<span>{esc(origin)}</span>")
        evidence = snippet(citation["evidence"])
        evidence_html = (
            f'<div class="evidence">{esc(evidence)}</div>' if evidence else ""
        )
        items.append(
            f'<li><div class="cite-head">{"".join(flags)}</div>'
            f'<div class="cite-title">{headline_html}</div>'
            f"{evidence_html}</li>"
        )
    return f'<ol class="cites">{"".join(items)}</ol>'


def render_levels(asset: dict[str, Any]) -> str:
    summary = asset["support_resistance"]
    if not summary["supports"] and not summary["resistances"]:
        return '<p class="sub">No causal S/R levels within 15% of spot.</p>'
    rows: list[str] = []
    for label, levels in (
        ("Support", summary["supports"]),
        ("Resistance", summary["resistances"]),
    ):
        for level in levels:
            rows.append(
                "<tr>"
                f"<td>{esc(label)}</td>"
                f'<td class="num mono">{esc(fmt_price(level["price"]))}</td>'
                f'<td class="mono">{esc(level["method"])}</td>'
                f'<td class="num mono">{level["strength"]:.3f}</td>'
                f'<td class="num mono">{int(level["touches"])}</td>'
                "</tr>"
            )
    return (
        "<details><summary>All ranked causal levels</summary>"
        '<div class="scroll"><table class="tbl"><thead><tr>'
        "<th>Side</th><th>Price</th><th>Method</th><th>Strength</th><th>Touches</th>"
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>'
    )


def render_forecast_table(asset: dict[str, Any], theme: ChartTheme) -> str:
    rows: list[str] = []
    for stage, prediction in asset["predictions"].items():
        current = prediction["current_price"]
        delta = (
            (prediction["pred_price_next"] / current - 1.0) * 100.0 if current else None
        )
        if prediction["pred_lower"] is not None and prediction["pred_upper"] is not None:
            interval = (
                f'{fmt_price(prediction["pred_lower"])}–'
                f'{fmt_price(prediction["pred_upper"])}'
            )
        else:
            interval = "—"
        actual = prediction["actual_price_next"]
        actual_ret = prediction["actual_log_return"]
        actual_str = (
            f"{fmt_price(actual)} ({fmt_percent(math.expm1(actual_ret), 2, signed=True)})"
            if actual is not None and actual_ret is not None
            else "—"
        )
        side = prediction["position_side"]
        side_class = {"long": "dir-bullish", "short": "dir-bearish"}.get(
            side, "dir-neutral"
        )
        highlight = (
            f' style="background:{theme.card_row_highlight}"'
            if stage == "interaction"
            else ""
        )
        rows.append(
            f"<tr{highlight}>"
            f"<td>{esc(STAGE_LABELS.get(stage, stage))}</td>"
            f'<td class="{side_class}">{esc(side)} {prediction["position_size"]:.2f}</td>'
            f'<td class="num mono">{esc(fmt_price(prediction["pred_price_next"]))} '
            f'<span class="{side_class}">({esc(f"{delta:+.2f}%" if delta is not None else "—")})</span></td>'
            f'<td class="mono">{esc(interval)}</td>'
            f'<td class="num mono">{esc(actual_str)}</td>'
            "</tr>"
        )
    return (
        '<div class="scroll"><table class="tbl compact"><thead><tr>'
        "<th>Stage</th><th>Pos</th><th>P̂ n+1 (Δ)</th>"
        "<th>80% PI</th><th>Actual (Δ)</th>"
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def render_asset_card(asset: dict[str, Any], theme: ChartTheme) -> str:
    summary = asset["support_resistance"]
    social = asset["social_summary"]
    rank = int(asset["exchange_rank"])
    first_close = asset["bars"][0]["close"]
    change = (asset["last_close"] / first_close - 1.0) * 100.0 if first_close else None
    change_class = "dir-neutral"
    if change is not None and change > 0:
        change_class = "dir-bullish"
    elif change is not None and change < 0:
        change_class = "dir-bearish"
    support = summary["nearest_support"]
    resistance = summary["nearest_resistance"]
    sent_score = social["weighted_sentiment_score"]
    sent_dir = social["sentiment_direction"]
    sent_class = {"bullish": "dir-bullish", "bearish": "dir-bearish"}.get(
        sent_dir, "dir-neutral"
    )
    sent_text = "—" if sent_score is None else f"{sent_score:+.3f}"
    followers_text = (
        f"{social['max_author_followers']:,}"
        if social["max_author_followers"] is not None
        else "—"
    )
    actual_hit = _is_forecast_hit(asset["predictions"]["interaction"])
    return f"""
<article class="asset ex-item" data-exch="{esc(asset["exchange"])}">
  <div class="asset-head">
    <div>
      <h3><span class="badge">#{rank}</span> {esc(asset["symbol"])} <span class="sub">· {esc(asset["name_en"])}</span></h3>
      <div class="sub">{esc(asset["name_local"])} · {esc(asset["exchange"])} · {esc(asset["currency"])}</div>
    </div>
    <div style="text-align:right">
      <div class="price mono">{esc(fmt_price(asset["last_close"]))}</div>
      <div class="sub {change_class}">{esc(f"{change:+.2f}% / {len(asset['bars'])}h" if change is not None else "—")}</div>
    </div>
  </div>
  <div class="srline">
    <span><span class="k">social</span> <span class="mono">{social["relevant_social_signals"]}/{social["raw_social_posts"]} rel</span></span>
    <span><span class="k">news</span> <span class="mono">{social["relevant_news_signals"]}</span></span>
    <span><span class="k">sentiment</span> <span class="mono {sent_class}">{esc(sent_text)} {esc(sent_dir)}</span></span>
    <span><span class="k">B/S/N</span> <span class="mono">{social["bullish_count"]}/{social["bearish_count"]}/{social["neutral_count"]}</span></span>
    <span><span class="k">causal eng</span> <span class="mono">{social["causal_likes"]:,} likes · {social["causal_views"]:,} views · {followers_text} max fol. · {social["causal_engagement_posts"]}/{social["raw_social_posts"]} scraped≤cutoff</span></span>
  </div>
  {svg_price_chart(asset, theme)}
  {render_price_legend(theme, actual_hit=actual_hit)}
  <div class="srline">
    <span><span class="k">S1</span> <span class="mono">{esc(fmt_price(support))}</span>
      {esc(f"({summary['dist_to_support_pct']:.2f}%)" if summary["dist_to_support_pct"] is not None else "")}</span>
    <span><span class="k">R1</span> <span class="mono">{esc(fmt_price(resistance))}</span>
      {esc(f"({summary['dist_to_resistance_pct']:.2f}%)" if summary["dist_to_resistance_pct"] is not None else "")}</span>
    <span><span class="k">ATR14</span> <span class="mono">{esc(fmt_price(summary["atr_14"]))}</span></span>
    <span><span class="k">cutoff</span> <span class="mono">{esc(fmt_utc(asset["as_of_close_utc"]))}</span></span>
  </div>
  {render_levels(asset)}
  <div>
    <h4>4-Stage Next-Bar Forecasts · <span class="sub mono">target {esc(fmt_target_window(asset["predictions"]["interaction"]["target_bar_open_utc"], asset["predictions"]["interaction"]["target_bar_close_utc"]))}</span></h4>
    {render_forecast_table(asset, theme)}
  </div>
  <details class="cite-fold">
    <summary>Grounded evidence · {len(asset["citations"])} of top 5</summary>
    {render_citations(asset)}
  </details>
</article>
"""


def render_exchange_table(exchange_code: str, assets: list[dict[str, Any]]) -> str:
    """Compact ranked summary table for one exchange fitting inside 2-column panels."""
    rows: list[str] = []
    for asset in assets:
        social = asset["social_summary"]
        forecast = asset["predictions"]["interaction"]
        sr = asset["support_resistance"]
        spot = float(forecast["current_price"])
        pred_next = float(forecast["pred_price_next"])
        delta = (pred_next / spot - 1.0) * 100.0 if spot else 0.0
        actual = forecast.get("actual_price_next")
        actual_ret = forecast.get("actual_log_return")
        if actual is not None and actual_ret is not None:
            actual_delta = math.expm1(float(actual_ret)) * 100.0
            actual_cls = (
                "dir-bullish"
                if actual_delta > 0
                else ("dir-bearish" if actual_delta < 0 else "dir-neutral")
            )
            actual_cell = (
                f'<span class="mono">{esc(fmt_price(actual))}</span><br>'
                f'<span class="mono {actual_cls}">({actual_delta:+.2f}%)</span>'
            )
        else:
            actual_cell = '<span class="sub">Pending</span>'

        score = social["weighted_sentiment_score"]
        sent_dir = social["sentiment_direction"]
        sent_class = {"bullish": "dir-bullish", "bearish": "dir-bearish"}.get(
            sent_dir, "dir-neutral"
        )
        side = forecast["position_side"]
        side_class = {"long": "dir-bullish", "short": "dir-bearish"}.get(
            side, "dir-neutral"
        )
        sup_txt = fmt_price(sr["nearest_support"])
        res_txt = fmt_price(sr["nearest_resistance"])
        eng_sub = f"{social['causal_likes']:,}L · {social['causal_views']:,}V"
        rows.append(
            "<tr>"
            f'<td class="mono"><b>#{int(asset["exchange_rank"])} {esc(asset["symbol"])}</b>'
            f'<div class="sub">{esc(asset["name_en"])}</div></td>'
            f'<td class="num mono">{social["relevant_social_signals"]}/{social["raw_social_posts"]}S · {social["relevant_news_signals"]}N'
            f'<div class="sub">{esc(eng_sub)}</div></td>'
            f'<td class="num mono {sent_class}">{"—" if score is None else f"{score:+.3f}"}'
            f'<div class="sub">{esc(sent_dir)}</div></td>'
            f'<td class="num mono">{esc(sup_txt)}<div class="sub">{esc(res_txt)}</div></td>'
            f'<td class="num mono">{esc(fmt_price(spot))} → {esc(fmt_price(pred_next))}'
            f'<div class="mono {side_class}">{esc(side)} {forecast["position_size"]:.2f} ({delta:+.2f}%)</div></td>'
            f'<td class="num">{actual_cell}</td>'
            "</tr>"
        )
    return (
        '<div class="scroll"><table class="tbl compact"><thead><tr>'
        "<th>Ticker</th><th style=\"text-align:right\">Soc/News &amp; Eng</th><th style=\"text-align:right\">Sent.</th>"
        '<th style="text-align:right">S1 / R1</th><th style="text-align:right">Spot → P̂ (Pos)</th>'
        '<th style="text-align:right">Actual (Δ)</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def render_ablation_table(scope: str, stages: dict[str, Any]) -> str:
    header = "".join(f"<th>{esc(METRIC_LABELS[key])}</th>" for key in METRIC_KEYS)
    body: list[str] = []
    for stage, evaluation in stages.items():
        metrics = evaluation["metrics"][scope]
        cells = "".join(
            f'<td class="num mono">{esc(fmt_metric(key, metrics[key]))}</td>'
            for key in METRIC_KEYS
        )
        body.append(
            f"<tr><td>{esc(STAGE_LABELS.get(stage, stage))}</td>"
            f'<td class="num mono">{int(metrics["n_rows"])}</td>'
            f"{cells}</tr>"
        )
    return (
        '<div class="scroll"><table class="tbl compact"><thead><tr>'
        "<th>Stage</th><th>OOS rows</th>"
        f'{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def render_golden_eval_section(golden: dict[str, Any]) -> str:
    """Render validated Golden Eval split metrics and model comparison table."""
    validate_golden_for_render(golden)
    selected = golden["selected_model"]
    dataset = golden["dataset"]
    overall = selected["overall"]
    dev = selected["dev"]
    held = selected["held_out"]

    def row(label: str, metrics: dict[str, Any]) -> str:
        return (
            "<tr>"
            f"<td>{esc(label)}</td>"
            f'<td class="num mono">{esc(metrics["items"])}</td>'
            f'<td class="num mono">{esc(metrics["parsed"])}</td>'
            f'<td class="num mono">{esc(fmt_percent(metrics["schema_parse_rate"]))}</td>'
            f'<td class="num mono">{esc(fmt_percent(metrics.get("direction_accuracy")))}</td>'
            f'<td class="num mono">{esc(fmt_percent(metrics.get("off_topic_accuracy")))}</td>'
            f'<td class="num mono">{esc(fmt_percent(metrics.get("price_recall")))}</td>'
            "</tr>"
        )

    split_table = (
        '<div class="scroll"><table class="tbl"><thead><tr>'
        "<th>Split</th><th>Items</th><th>Parsed</th><th>Schema parse</th>"
        "<th>Direction</th><th>Off-topic</th><th>Price recall</th>"
        "</tr></thead><tbody>"
        f"{row('Overall', overall)}{row('Dev', dev)}{row('Held-out', held)}"
        "</tbody></table></div>"
    )

    comp_rows: list[str] = []
    for entry in golden["model_comparison"]:
        metrics = entry.get("metrics") or {}
        overall_m = metrics.get("overall", {}) if isinstance(metrics, dict) else {}
        dev_m = metrics.get("dev", {}) if isinstance(metrics, dict) else {}
        held_m = metrics.get("held_out", {}) if isinstance(metrics, dict) else {}
        note_text = entry.get("note")
        error = entry.get("error")
        if not note_text and isinstance(error, dict):
            note_text = f"HTTP {error.get('http_status')} {error.get('type')}: {error.get('message')}"
        comp_rows.append(
            "<tr>"
            f'<td class="mono" style="white-space:normal">{esc(entry["model"])}</td>'
            f'<td style="white-space:normal">{esc(entry["status"])}</td>'
            f'<td class="num mono">{esc(fmt_percent(overall_m.get("schema_parse_rate")))}</td>'
            f'<td class="num mono">{esc(fmt_percent(dev_m.get("direction_accuracy")))}</td>'
            f'<td class="num mono">{esc(fmt_percent(held_m.get("direction_accuracy")))}</td>'
            f'<td style="white-space:normal;min-width:110px">{esc(note_text or "—")}</td>'
            "</tr>"
        )
    comparison_table = (
        '<div class="scroll"><table class="tbl compact"><thead><tr>'
        "<th>Model</th><th>Status</th><th>Parse</th><th>Dev Dir</th>"
        "<th>Held-Out</th><th>Note</th>"
        f'</tr></thead><tbody>{"".join(comp_rows)}</tbody></table></div>'
    )
    return (
        f'<p class="sub">Frozen prompt <span class="mono">{esc(golden["prompt_version"])}</span> · '
        f'<span class="mono">{esc(dataset["items"])}</span> items ({esc(dataset["dev"])} dev + '
        f'{esc(dataset["held_out"])} held-out) · Selected: <b>{esc(selected["model"])}</b> · '
        f'Baseline: <span class="mono">{esc(golden["captured_on"])}</span></p>'
        f"{split_table}"
        '<h4 style="margin-top:16px">Model Comparison</h4>'
        f"{comparison_table}"
    )


def render_backfill_section(telemetry: dict[str, Any]) -> str:
    """Render extraction pass recovery, live failure counts, and relevance funnel."""
    golden = telemetry["golden_eval"]
    backfill = golden["extraction_backfill"]
    pass_1 = backfill["pass_1"]
    pass_2 = backfill["pass_2"]
    final = backfill["final"]
    tokens = backfill["token_totals"]
    live = telemetry["live"]
    gate = golden["relevance_gate"]

    failure_types = ", ".join(
        f"{entry['error_type']}={entry['count']}" for entry in live["failure_types"]
    ) or "—"

    funnel_rows: list[str] = []
    for entry in live["per_source"]:
        width = max(0.0, min(100.0, entry["share"] * 100.0))
        funnel_rows.append(
            "<tr>"
            f'<td class="mono">{esc(entry["source"])}</td>'
            f'<td>{esc(entry["exchange"])}</td>'
            f'<td class="num mono">{entry["total"]:,}</td>'
            f'<td class="num mono">{entry["relevant"]:,}</td>'
            f'<td class="num mono">{fmt_percent(entry["share"])}</td>'
            f'<td><div class="meter"><span style="width:{width:.1f}%"></span></div></td>'
            "</tr>"
        )

    mismatch_html = ""
    if telemetry["mismatches"]:
        items = "".join(f"<li>{esc(item)}</li>" for item in telemetry["mismatches"])
        mismatch_html = (
            '<div class="note"><b>Baseline vs live drift:</b> '
            f"<ul>{items}</ul></div>"
        )

    return f"""
{mismatch_html}
<p class="sub">{esc(gate["rationale"])} Baseline: <span class="mono">{esc(gate["retained"])} / {esc(gate["total_signals"])}</span> ({fmt_percent(gate["retained_share"])}); live: <span class="mono">{live["relevant_signals"]:,} / {live["total_signals"]:,}</span> ({fmt_percent(live["relevant_share"])}) with <span class="mono">{esc(gate["rule"])}</span>.</p>
<div class="scroll"><table class="tbl"><thead><tr>
  <th>Source</th><th>Exchange</th><th>Signals</th><th>Retained</th><th>Share</th><th>Coverage</th>
</tr></thead><tbody>{"".join(funnel_rows)}</tbody></table></div>
<h4 style="margin-top:16px">Backfill Pass Recovery &amp; Token Telemetry</h4>
<p class="sub">{esc(backfill["counting_unit"])}</p>
<div class="scroll"><table class="tbl compact"><thead><tr>
  <th>Pass</th><th>Queued</th><th>Extracted</th><th>Recovered</th><th>Failed</th><th>Notes</th>
</tr></thead><tbody>
  <tr><td>Pass 1</td><td class="num mono">{esc(pass_1["queued"])}</td><td class="num mono">{esc(pass_1["extracted"])}</td><td class="num mono">—</td><td class="num mono">{esc(pass_1["failed"])}</td><td style="white-space:normal">{esc(", ".join(f"{k}={v}" for k, v in pass_1["failure_types"].items()))}</td></tr>
  <tr><td>Pass 2</td><td class="num mono">{esc(pass_2["queued"])}</td><td class="num mono">—</td><td class="num mono">{esc(pass_2["recovered"])}</td><td class="num mono">{esc(pass_2["failed"])}</td><td style="white-space:normal">{esc(pass_2["note"])}</td></tr>
  <tr><td>Final</td><td class="num mono">—</td><td class="num mono">{esc(final["extracted"])}</td><td class="num mono">—</td><td class="num mono">—</td><td style="white-space:normal">{esc(fmt_percent(final["extracted_share"]))} of signal rows extracted</td></tr>
</tbody></table></div>
<div class="srline" style="margin-top:10px">
  <span><span class="k">failed_extractions (live)</span> <span class="mono">{live["failed_extractions"]:,} ({esc(failure_types)})</span></span>
  <span><span class="k">golden tokens</span> <span class="mono">{int(tokens["prompt_tokens"]):,} / {int(tokens["completion_tokens"]):,}</span></span>
  <span><span class="k">live tokens</span> <span class="mono">{live["prompt_tokens"]:,} / {live["completion_tokens"]:,}</span></span>
</div>
"""


def render_ledger_table(payload: dict[str, Any]) -> str:
    """Render all ticker x stage prediction ledger rows (filterable via data-exch)."""
    rows: list[str] = []
    for asset in payload["assets"]:
        for stage, prediction in asset["predictions"].items():
            verified = prediction["verified_at"] is not None
            actual = prediction["actual_price_next"]
            actual_return = prediction["actual_log_return"]
            interval = (
                f'{fmt_price(prediction["pred_lower"])}–'
                f'{fmt_price(prediction["pred_upper"])}'
                if prediction["pred_lower"] is not None
                and prediction["pred_upper"] is not None
                else "—"
            )
            side = prediction["position_side"]
            side_class = {"long": "dir-bullish", "short": "dir-bearish"}.get(
                side, "dir-neutral"
            )
            actual_ret_str = (
                fmt_percent(math.expm1(actual_return), 2, signed=True)
                if actual_return is not None
                else "—"
            )
            window_str = fmt_target_window(
                prediction["target_bar_open_utc"],
                prediction["target_bar_close_utc"],
            )
            rows.append(
                f'<tr class="ex-row" data-exch="{esc(asset["exchange"])}">'
                f'<td class="mono"><b>{esc(asset["symbol"])}</b></td>'
                f'<td>{esc(STAGE_LABELS.get(stage, stage))}</td>'
                f'<td class="mono">{esc(window_str)}</td>'
                f'<td class="num mono">{esc(fmt_price(prediction["pred_price_next"]))}</td>'
                f'<td class="mono">{esc(interval)}</td>'
                f'<td class="{side_class}">{esc(side)}</td>'
                f'<td class="num mono">{prediction["position_size"]:.2f}</td>'
                f'<td class="num mono">{esc(fmt_price(actual))}</td>'
                f'<td class="num mono">{esc(actual_ret_str)}</td>'
                f"<td>{status_pill(verified)}</td>"
                "</tr>"
            )
    return (
        '<div class="scroll"><table class="tbl compact"><thead><tr>'
        "<th>Ticker</th><th>Stage</th><th>Target UTC</th><th>P̂ n+1</th>"
        "<th>80% PI</th><th>Side</th><th>Size</th><th>Actual</th><th>Actual Δ</th>"
        f'<th>Status</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def render_settlement_table(settlement: dict[str, Any]) -> str:
    """Render concise 4-stage live settlement scoreboard when verified rows exist."""
    if settlement["verified_predictions"] == 0:
        return (
            '<p class="sub">No predictions have settled yet; run '
            '<span class="mono">hengseng ingest-market &amp;&amp; hengseng verify-predictions</span> '
            "once the target bars close.</p>"
        )
    rows: list[str] = []
    by_stage = settlement["by_stage"]
    for stage in ("price_tech", "sr_enhanced", "sentiment", "interaction"):
        m = by_stage[stage]
        sign_str = (
            f'{m["sign_hits"]}/{m["sign_total"]} ({fmt_percent(m["sign_accuracy"], 0)})'
            if m["sign_total"]
            else "—"
        )
        traded_str = f'{m["traded_hits"]}/{m["traded_total"]}' if m["traded_total"] else "—"
        pi_str = (
            f'{m["pi_hits"]}/{m["pi_total"]} ({fmt_percent(m["pi_coverage"], 0)})'
            if m["pi_total"]
            else "—"
        )
        rows.append(
            "<tr>"
            f"<td>{esc(STAGE_LABELS.get(stage, stage))}</td>"
            f'<td class="num mono">{m["verified"]}/{m["total"]}</td>'
            f'<td class="num mono">{esc(sign_str)}</td>'
            f'<td class="num mono">{esc(traded_str)}</td>'
            f'<td class="num mono">{esc(pi_str)}</td>'
            f'<td class="num mono">{esc(fmt_number(m["rmse"], 5))}</td>'
            f'<td class="num mono">{esc(fmt_number(m["zero_rmse"], 5))}</td>'
            f'<td class="num mono">{esc(fmt_metric("price_mape_pct", m["price_mape_pct"]))}</td>'
            f'<td class="num mono">{esc(fmt_metric("zero_baseline_mape_pct", m["zero_mape_pct"]))}</td>'
            f'<td class="num mono dir-bullish">{esc(fmt_percent(m["ew_gross_return"], 2, signed=True))}</td>'
            "</tr>"
        )
    return (
        '<div class="scroll"><table class="tbl"><thead><tr>'
        "<th>Stage</th><th>Verified</th><th>Sign Acc.</th><th>Active Hits</th>"
        "<th>80% PI Cov.</th><th>RMSE</th><th>Zero RMSE</th><th>Price MAPE</th>"
        "<th>Zero MAPE</th><th>EW Gross Ret</th>"
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def render_matched_note(ablation: dict[str, Any]) -> str:
    note = ablation["matched_sentiment_note"]
    return f"""
<div class="note">
  <b>Honest Matched-Window Note.</b> Stage 3–4 sentiment ablations are evaluated on
  <b>{note["n_rows"]} pooled OOS rows</b> ({note["bars_per_asset"]} hourly bars per ticker,
  ≈{note["approx_trading_days"]} trading days) since
  <span class="mono">{esc(fmt_utc(note["window_start_utc"]))}</span>, rather than the full
  multi-month technical history.
  <ul>
    <li>Every position change is charged <b>{note["cost_bps"]:g} bps</b> one-way; hourly rebalancing makes turnover drag material.</li>
    <li>Matched-window IC and directional accuracy carry wide confidence intervals and are reported alongside negative net Sharpes without post-hoc smoothing.</li>
    <li>Historical evidence uses <span class="mono">published_at ≤ as_of_close_utc</span> and mutable engagement uses <span class="mono">scraped_at ≤ as_of_close_utc</span>.</li>
  </ul>
</div>"""
