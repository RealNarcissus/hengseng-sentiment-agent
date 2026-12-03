"""Self-contained, dependency-free HTML renderer for the Slice 5 report.

Every chart is server-rendered SVG and every interaction is CSS-only, so the
single output file renders identically from ``file://`` with no network
access. All dynamic strings pass through :func:`html.escape(..., quote=True)`;
anchors are only emitted for URLs already validated as absolute ``http(s)``.
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from ..config import PROJECT_ROOT
from .data import (
    DEFAULT_GOLDEN_EVAL_PATH,
    METRIC_KEYS,
    METRIC_SCOPES,
    ReportResult,
    _safe_url,
    build_report_payload,
)

DEFAULT_HTML_REPORT_PATH = PROJECT_ROOT / "data" / "hengseng_report.html"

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
    "zero_baseline_rmse": "Zero RMSE",
    "price_mape_pct": "Price MAPE",
    "zero_baseline_mape_pct": "Zero MAPE",
    "directional_accuracy": "Dir. acc",
    "spearman_ic": "IC",
    "spearman_pvalue": "IC p",
    "gross_sharpe": "Gross SR",
    "net_sharpe": "Net SR",
    "total_net_return": "Net ret",
    "hit_rate": "Hit rate",
    "max_drawdown": "Max DD",
    "avg_turnover": "Turnover",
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

STYLE = """
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:#0b1120;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;font-size:14px;line-height:1.55}
a{color:#7dd3fc;text-decoration:none}
a:hover{text-decoration:underline}
.wrap{max-width:1440px;margin:0 auto;padding:30px 22px 64px}
header h1{font-size:25px;margin:0 0 6px;letter-spacing:-0.3px}
.sub{color:#94a3b8;font-size:12.5px}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}
.chip{background:#111a2e;border:1px solid #1f2b45;border-radius:999px;padding:4px 12px;font-size:12px;color:#cbd5e1}
.chip b{color:#e2e8f0}
.tabs>input{position:absolute;opacity:0;pointer-events:none}
.tabbar{display:flex;flex-wrap:wrap;gap:6px;border-bottom:1px solid #1f2b45;margin:24px 0 22px}
.tabbar label{padding:9px 16px;cursor:pointer;color:#94a3b8;border:1px solid transparent;border-bottom:none;border-radius:8px 8px 0 0;font-weight:600;font-size:13px}
.tabbar label:hover{color:#e2e8f0}
#tab-hkex:focus-visible~.tabbar label[for="tab-hkex"],
#tab-krx:focus-visible~.tabbar label[for="tab-krx"],
#tab-ablation:focus-visible~.tabbar label[for="tab-ablation"],
#tab-telemetry:focus-visible~.tabbar label[for="tab-telemetry"]{outline:2px solid #2dd4bf;outline-offset:2px}
.panel{display:none}
#tab-hkex:checked~.tabbar label[for="tab-hkex"],
#tab-krx:checked~.tabbar label[for="tab-krx"],
#tab-ablation:checked~.tabbar label[for="tab-ablation"],
#tab-telemetry:checked~.tabbar label[for="tab-telemetry"]{color:#2dd4bf;background:#0f1a2e;border-color:#1f2b45}
#tab-hkex:checked~#panel-hkex,#tab-krx:checked~#panel-krx,
#tab-ablation:checked~#panel-ablation,#tab-telemetry:checked~#panel-telemetry{display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:18px}
.card{background:#0f172a;border:1px solid #1f2b45;border-radius:12px;padding:16px 18px;margin-bottom:18px}
.asset{background:#0f172a;border:1px solid #1f2b45;border-radius:12px;padding:16px 18px;display:flex;flex-direction:column;gap:12px}
.asset-head{display:flex;justify-content:space-between;gap:10px;align-items:flex-start}
.asset-head h3{margin:0;font-size:16px}
.badge{display:inline-block;border:1px solid #1f2b45;background:#111a2e;border-radius:6px;padding:1px 7px;font-size:10.5px;letter-spacing:0.6px;color:#94a3b8;text-transform:uppercase}
.price{font-size:21px;font-weight:650}
.srline{display:flex;flex-wrap:wrap;gap:14px;font-size:12.5px}
.srline .k{color:#64748b}
.tbl{width:100%;border-collapse:collapse;font-size:12px}
.tbl th{color:#64748b;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;font-size:10.5px;text-align:left;padding:6px 8px;border-bottom:1px solid #1f2b45;white-space:nowrap}
.tbl td{padding:6px 8px;border-bottom:1px solid #131f36;white-space:nowrap}
.tbl tr:last-child td{border-bottom:none}
.tbl td.num{text-align:right}
.scroll{overflow-x:auto}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11px;font-weight:650}
.pill.ok{background:#052e16;color:#4ade80;border:1px solid #166534}
.pill.pending{background:#2a2109;color:#fbbf24;border:1px solid #78350f}
.dir-bullish{color:#4ade80}
.dir-bearish{color:#f87171}
.dir-neutral{color:#94a3b8}
.src{background:#111a2e;border:1px solid #1f2b45;border-radius:6px;padding:1px 8px;color:#cbd5e1;font-size:11px;text-transform:uppercase;letter-spacing:0.05em}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:11px;color:#94a3b8}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.meter{height:8px;background:#1e293b;border-radius:999px;overflow:hidden;min-width:90px}
.meter>span{display:block;height:100%;background:#2dd4bf}
.cites{margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:10px}
.cites li{border-left:2px solid #1f2b45;padding-left:10px}
.cite-head{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:11.5px;color:#94a3b8}
.evidence{font-size:12.5px;color:#cbd5e1;margin-top:2px}
.note{background:#111a2e;border:1px solid #1f2b45;border-left:3px solid #f59e0b;border-radius:8px;padding:12px 14px;color:#cbd5e1;font-size:13px}
.note ul{margin:6px 0 0;padding-left:18px}
.note li{margin:3px 0}
details summary{cursor:pointer;color:#94a3b8;font-size:12px;margin:4px 0}
details[open] summary{color:#cbd5e1}
h2{font-size:18px;margin:4px 0 12px}
h3{font-size:14px;margin:16px 0 8px;color:#cbd5e1}
h3:first-child{margin-top:0}
.foot{margin-top:34px;color:#64748b;font-size:11.5px}
.split{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:18px}
.chart{width:100%;height:auto;display:block}
@media (max-width:640px){.grid{grid-template-columns:1fr}.wrap{padding:20px 12px 48px}}
"""


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _fmt_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value):,.{digits}f}"


def _fmt_price(value: Any) -> str:
    if value is None:
        return "—"
    number = float(value)
    if abs(number) >= 1000:
        return f"{number:,.1f}"
    if abs(number) >= 10:
        return f"{number:,.2f}"
    return f"{number:,.3f}"


def _fmt_percent(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:,.{digits}f}%"


def _fmt_metric(key: str, value: Any) -> str:
    if value is None:
        return "—"
    if key in ("price_mape_pct", "zero_baseline_mape_pct"):
        return f"{float(value):.2f}%"
    if key in PERCENT_METRICS:
        return _fmt_percent(value)
    if key in ("spearman_ic", "spearman_pvalue"):
        return _fmt_number(value, 3)
    if key in ("rmse", "zero_baseline_rmse"):
        return _fmt_number(value, 5)
    if key in ("annualization_factor",):
        return _fmt_number(value, 1)
    return _fmt_number(value, 2)


def _fmt_utc(value: str | None) -> str:
    if not value:
        return "—"
    stamp = datetime.fromisoformat(value).astimezone(timezone.utc)
    return stamp.strftime("%Y-%m-%d %H:%MZ")


def _pill(verified: bool) -> str:
    if verified:
        return '<span class="pill ok">Verified</span>'
    return '<span class="pill pending">Pending</span>'


def _snippet(text: Any, limit: int = 280) -> str:
    if not text:
        return ""
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[: limit - 1]}…"


def _svg_price_chart(asset: dict[str, Any]) -> str:
    bars = asset["bars"]
    summary = asset["support_resistance"]
    forecast = asset["predictions"]["interaction"]
    crowd = asset.get("crowd_price_level")

    width, height = 760.0, 300.0
    left, right, top, bottom = 66.0, 116.0, 16.0, 38.0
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
    ]
    finite = [float(value) for value in candidates if value is not None]
    if finite:
        low = min(low, *finite)
        high = max(high, *finite)
    span = high - low
    padding = span * 0.07 if span > 0 else max(abs(high) * 0.01, 1e-6)
    low -= padding
    high += padding
    if high <= low:
        high = low + max(abs(low) * 0.01, 1e-6)

    def x_at(index: int) -> float:
        return left + plot_width * (index / (slots - 1))

    def y_at(value: float) -> float:
        return top + plot_height * (1.0 - (value - low) / (high - low))

    parts: list[str] = [
        f'<svg class="chart" viewBox="0 0 {width:.0f} {height:.0f}" '
        'role="img" xmlns="http://www.w3.org/2000/svg" '
        f'aria-label="{_esc(asset["symbol"])} 40-bar trajectory with '
        'support, resistance and forecast interval">'
    ]

    # Horizontal grid and price labels.
    for step in range(5):
        value = low + (high - low) * step / 4.0
        y = y_at(value)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_width:.1f}" '
            f'y2="{y:.1f}" stroke="#1f2b45" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 3.5:.1f}" fill="#64748b" '
            f'font-size="10" text-anchor="end" '
            f'font-family="ui-monospace,monospace">{_esc(_fmt_price(value))}</text>'
        )

    # Min-max envelope of the retained bars.
    high_points = " ".join(
        f"{x_at(index):.1f},{y_at(bar['high']):.1f}"
        for index, bar in enumerate(bars)
    )
    low_points = " ".join(
        f"{x_at(index):.1f},{y_at(bar['low']):.1f}"
        for index, bar in reversed(list(enumerate(bars)))
    )
    parts.append(
        f'<polygon points="{high_points} {low_points}" fill="#2dd4bf" '
        'fill-opacity="0.10" stroke="none" />'
    )

    # Closing-price trajectory.
    close_points = " ".join(
        f"{x_at(index):.1f},{y_at(bar['close']):.1f}"
        for index, bar in enumerate(bars)
    )
    parts.append(
        f'<polyline points="{close_points}" fill="none" stroke="#7dd3fc" '
        'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" />'
    )

    def dashed_level(value: float | None, colour: str, label: str) -> None:
        if value is None:
            return
        y = y_at(float(value))
        if y < top - 2 or y > top + plot_height + 2:
            return
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_width:.1f}" '
            f'y2="{y:.1f}" stroke="{colour}" stroke-width="1.2" '
            'stroke-dasharray="5 4" />'
        )
        parts.append(
            f'<text x="{left + plot_width + 6:.1f}" y="{y + 3.5:.1f}" '
            f'fill="{colour}" font-size="10" '
            f'font-family="ui-monospace,monospace">'
            f"{_esc(label)} {_esc(_fmt_price(value))}</text>"
        )

    dashed_level(summary["nearest_support"], "#22c55e", "S1")
    dashed_level(summary["nearest_resistance"], "#ef4444", "R1")

    if crowd is not None:
        y = y_at(float(crowd))
        if top - 2 <= y <= top + plot_height + 2:
            x = x_at(len(bars) - 1)
            parts.append(
                f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{y:.1f}" '
                'stroke="#f59e0b" stroke-width="1" stroke-dasharray="2 4" />'
            )
            parts.append(
                f'<path d="M {x:.1f} {y - 4:.1f} L {x + 4:.1f} {y:.1f} '
                f'L {x:.1f} {y + 4:.1f} L {x - 4:.1f} {y:.1f} Z" '
                'fill="#f59e0b" />'
            )
            parts.append(
                f'<text x="{x - 7:.1f}" y="{y - 7:.1f}" fill="#f59e0b" '
                'font-size="9" text-anchor="end" '
                'font-family="ui-monospace,monospace">'
                f"crowd {_esc(_fmt_price(crowd))}</text>"
            )

    # Forecast slot: n+1 point plus the 80% prediction interval.
    forecast_x = x_at(len(bars))
    if forecast["pred_lower"] is not None and forecast["pred_upper"] is not None:
        upper_y = y_at(float(forecast["pred_upper"]))
        lower_y = y_at(float(forecast["pred_lower"]))
        parts.append(
            f'<rect x="{forecast_x - 7:.1f}" y="{upper_y:.1f}" width="14" '
            f'height="{max(lower_y - upper_y, 1.0):.1f}" fill="#f59e0b" '
            'fill-opacity="0.22" stroke="#f59e0b" stroke-opacity="0.5" '
            'stroke-width="1" rx="2" />'
        )
    last_close = bars[-1]["close"]
    parts.append(
        f'<line x1="{x_at(len(bars) - 1):.1f}" y1="{y_at(last_close):.1f}" '
        f'x2="{forecast_x:.1f}" y2="{y_at(forecast["pred_price_next"]):.1f}" '
        'stroke="#2dd4bf" stroke-width="1.2" stroke-dasharray="3 3" />'
    )
    parts.append(
        f'<circle cx="{forecast_x:.1f}" cy="{y_at(forecast["pred_price_next"]):.1f}" '
        'r="4" fill="#2dd4bf" stroke="#0b1120" stroke-width="1.5" />'
    )
    parts.append(
        f'<text x="{forecast_x:.1f}" y="{top - 4:.1f}" fill="#2dd4bf" '
        'font-size="9" text-anchor="middle" '
        'font-family="ui-monospace,monospace">n+1</text>'
    )

    parts.append(
        f'<line x1="{left:.1f}" y1="{top + plot_height:.1f}" '
        f'x2="{left + plot_width:.1f}" y2="{top + plot_height:.1f}" '
        'stroke="#1f2b45" stroke-width="1" />'
    )
    first_label = _fmt_utc(bars[0]["bar_end_utc"])[:16] + "Z"
    last_label = _fmt_utc(bars[-1]["bar_end_utc"])[:16] + "Z"
    parts.append(
        f'<text x="{left:.1f}" y="{top + plot_height + 18:.1f}" fill="#64748b" '
        f'font-size="10" font-family="ui-monospace,monospace">{_esc(first_label)}</text>'
    )
    parts.append(
        f'<text x="{left + plot_width:.1f}" y="{top + plot_height + 18:.1f}" '
        'fill="#64748b" font-size="10" text-anchor="end" '
        f'font-family="ui-monospace,monospace">{_esc(last_label)}</text>'
    )
    parts.append(
        f'<text x="{(left + left + plot_width) / 2:.1f}" '
        f'y="{height - 6:.1f}" fill="#475569" font-size="10" '
        'text-anchor="middle" font-family="ui-monospace,monospace">'
        f"closes through {_esc(_fmt_utc(asset['as_of_close_utc']))} · "
        "last 40 × 1h bars · forecast at n+1</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def _svg_feature_importance(items: list[tuple[str, float]]) -> str:
    if not items:
        return '<p class="sub">No feature importances available.</p>'
    width = 620.0
    row_height = 24.0
    label_width = 172.0
    bar_width = width - label_width - 78.0
    height = row_height * len(items) + 14.0
    maximum = max(value for _, value in items) or 1.0
    parts = [
        f'<svg class="chart" viewBox="0 0 {width:.0f} {height:.0f}" '
        'role="img" xmlns="http://www.w3.org/2000/svg" '
        'aria-label="Top interaction-stage feature importances">'
    ]
    for index, (name, value) in enumerate(items):
        y = 8.0 + index * row_height
        length = max((value / maximum) * bar_width, 1.5)
        parts.append(
            f'<text x="0" y="{y + 12.5:.1f}" fill="#94a3b8" font-size="11" '
            f'font-family="ui-monospace,monospace">{_esc(name)}</text>'
        )
        parts.append(
            f'<rect x="{label_width:.1f}" y="{y + 1:.1f}" width="{bar_width:.1f}" '
            f'height="16" fill="#16233d" rx="3" />'
        )
        parts.append(
            f'<rect x="{label_width:.1f}" y="{y + 1:.1f}" width="{length:.2f}" '
            'height="16" fill="#2dd4bf" rx="3" />'
        )
        parts.append(
            f'<text x="{label_width + bar_width + 8:.1f}" y="{y + 12.5:.1f}" '
            'fill="#cbd5e1" font-size="10.5" '
            f'font-family="ui-monospace,monospace">{value * 100:.2f}%</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _render_legend() -> str:
    return (
        '<div class="legend">'
        '<span><i style="background:#7dd3fc"></i>1h close</span>'
        '<span><i style="background:#2dd4bf;opacity:.45"></i>min–max range</span>'
        '<span><i style="background:#22c55e"></i>S1 support</span>'
        '<span><i style="background:#ef4444"></i>R1 resistance</span>'
        '<span><i style="background:#f59e0b"></i>n+1 forecast / 80% PI</span>'
        '<span><i style="background:#f59e0b;border-radius:50%"></i>crowd target</span>'
        "</div>"
    )


def _render_citations(asset: dict[str, Any]) -> str:
    citations = asset["citations"]
    if not citations:
        return (
            '<p class="sub">No ticker-relevant signals with '
            "relevance_confidence ≥ 0.5 published at or before the cutoff.</p>"
        )
    items: list[str] = []
    for citation in citations:
        direction = citation["direction"]
        direction_class = {
            "bullish": "dir-bullish",
            "bearish": "dir-bearish",
        }.get(direction, "dir-neutral")
        headline = citation["title"] or "(untitled)"
        safe_href = _safe_url(citation.get("url"))
        if safe_href:
            headline_html = (
                f'<a href="{_esc(safe_href)}" rel="noopener noreferrer" '
                f'target="_blank">{_esc(headline)}</a>'
            )
        else:
            headline_html = _esc(headline)
        flags = [
            f'<span class="src">{_esc(citation["source"])}</span>',
            f'<span class="mono">UTC {_esc(_fmt_utc(citation["published_at_utc"]))}</span>',
            f'<span class="mono">{_esc(citation["published_at_local"])}</span>',
            f'<span class="{direction_class}">{_esc(direction)}</span>',
            f'<span class="mono">sent {citation["sentiment_score"]:+.2f}</span>',
            f'<span class="mono">conv {citation["conviction"]:.2f}</span>',
            f'<span class="mono">rel {citation["relevance_confidence"]:.2f}</span>',
        ]
        if citation["is_sarcastic"]:
            flags.append('<span class="pill pending">sarcastic</span>')
        if citation["crowd_price_level"] is not None:
            flags.append(
                f'<span class="mono">crowd {_esc(_fmt_price(citation["crowd_price_level"]))}</span>'
            )
        origin = citation["origin"]
        if origin:
            flags.append(f'<span>{_esc(origin)}</span>')
        evidence = _snippet(citation["evidence"])
        evidence_html = (
            f'<div class="evidence">{_esc(evidence)}</div>' if evidence else ""
        )
        items.append(
            f"<li><div class=\"cite-head\">{''.join(flags)}</div>"
            f'<div style="font-size:13px;margin-top:1px">{headline_html}</div>'
            f"{evidence_html}</li>"
        )
    return f'<ol class="cites">{"".join(items)}</ol>'


def _render_levels(asset: dict[str, Any]) -> str:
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
                f"<td>{_esc(label)}</td>"
                f'<td class="num mono">{_esc(_fmt_price(level["price"]))}</td>'
                f'<td class="mono">{_esc(level["method"])}</td>'
                f'<td class="num mono">{level["strength"]:.3f}</td>'
                f'<td class="num mono">{int(level["touches"])}</td>'
                "</tr>"
            )
    return (
        '<details><summary>All ranked causal levels</summary>'
        '<div class="scroll"><table class="tbl"><thead><tr>'
        "<th>Side</th><th>Price</th><th>Method</th><th>Strength</th><th>Touches</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></details>"
    )


def _render_forecast_table(asset: dict[str, Any]) -> str:
    rows: list[str] = []
    for stage, prediction in asset["predictions"].items():
        current = prediction["current_price"]
        delta = (
            (prediction["pred_price_next"] / current - 1.0) * 100.0
            if current
            else None
        )
        if prediction["pred_lower"] is not None and prediction["pred_upper"] is not None:
            interval = (
                f'{_fmt_price(prediction["pred_lower"])} – '
                f'{_fmt_price(prediction["pred_upper"])}'
            )
        else:
            interval = "—"
        side = prediction["position_side"]
        side_class = {"long": "dir-bullish", "short": "dir-bearish"}.get(
            side, "dir-neutral"
        )
        highlight = ' style="background:#0f1a2e"' if stage == "interaction" else ""
        rows.append(
            f"<tr{highlight}>"
            f"<td>{_esc(STAGE_LABELS.get(stage, stage))}</td>"
            f'<td class="{side_class}">{_esc(side)}</td>'
            f'<td class="num mono">{prediction["position_size"]:.2f}</td>'
            f'<td class="num mono">{_esc(_fmt_price(prediction["pred_price_next"]))}</td>'
            f'<td class="num mono">{_esc(f"{delta:+.2f}%" if delta is not None else "—")}</td>'
            f'<td class="mono">{_esc(interval)}</td>'
            f'<td class="mono">{_esc(_fmt_utc(prediction["target_bar_open_utc"]))}</td>'
            "</tr>"
        )
    return (
        '<div class="scroll"><table class="tbl"><thead><tr>'
        "<th>Stage</th><th>Side</th><th>Size</th><th>P̂ n+1</th><th>Δ</th>"
        "<th>80% PI</th><th>Target (UTC)</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _render_asset_card(asset: dict[str, Any]) -> str:
    summary = asset["support_resistance"]
    social = asset["social_summary"]
    rank = int(asset["exchange_rank"])
    first_close = asset["bars"][0]["close"]
    change = (
        (asset["last_close"] / first_close - 1.0) * 100.0 if first_close else None
    )
    change_class = "dir-neutral"
    if change is not None and change > 0:
        change_class = "dir-bullish"
    elif change is not None and change < 0:
        change_class = "dir-bearish"
    support = summary["nearest_support"]
    resistance = summary["nearest_resistance"]
    sent_score = social["weighted_sentiment_score"]
    sent_dir = social["sentiment_direction"]
    sent_class = {
        "bullish": "dir-bullish",
        "bearish": "dir-bearish",
    }.get(sent_dir, "dir-neutral")
    sent_text = "—" if sent_score is None else f"{sent_score:+.3f}"
    followers_text = (
        f"{social['max_author_followers']:,}"
        if social["max_author_followers"] is not None
        else "—"
    )
    return f"""
<article class="asset">
  <div class="asset-head">
    <div>
      <h3><span class="badge">#{rank}</span> {_esc(asset["symbol"])} <span class="sub">· {_esc(asset["name_en"])}</span></h3>
      <div class="sub">{_esc(asset["name_local"])} · {_esc(asset["exchange"])} ·
        {_esc(asset["currency"])}</div>
    </div>
    <div style="text-align:right">
      <div class="price mono">{_esc(_fmt_price(asset["last_close"]))}</div>
      <div class="sub {change_class}">{_esc(f"{change:+.2f}% / 40h" if change is not None else "—")}</div>
    </div>
  </div>
  <div class="srline">
    <span><span class="k">social</span> <span class="mono">{social["relevant_social_signals"]}/{social["raw_social_posts"]} rel</span></span>
    <span><span class="k">news</span> <span class="mono">{social["relevant_news_signals"]}</span></span>
    <span><span class="k">sentiment</span> <span class="mono {sent_class}">{_esc(sent_text)} {_esc(sent_dir)}</span></span>
    <span><span class="k">B/S/N</span> <span class="mono">{social["bullish_count"]}/{social["bearish_count"]}/{social["neutral_count"]}</span></span>
    <span><span class="k">causal eng</span> <span class="mono">{social["causal_likes"]:,} likes · {social["causal_views"]:,} views · {followers_text} max fol. · {social["causal_engagement_posts"]}/{social["raw_social_posts"]} scraped≤cutoff</span></span>
  </div>
  {_svg_price_chart(asset)}
  {_render_legend()}
  <div class="srline">
    <span><span class="k">S1</span> <span class="mono">{_esc(_fmt_price(support))}</span>
      {_esc(f"({summary['dist_to_support_pct']:.2f}%)" if summary["dist_to_support_pct"] is not None else "")}</span>
    <span><span class="k">R1</span> <span class="mono">{_esc(_fmt_price(resistance))}</span>
      {_esc(f"({summary['dist_to_resistance_pct']:.2f}%)" if summary["dist_to_resistance_pct"] is not None else "")}</span>
    <span><span class="k">ATR14</span> <span class="mono">{_esc(_fmt_price(summary["atr_14"]))}</span></span>
    <span><span class="k">cutoff</span> <span class="mono">{_esc(_fmt_utc(asset["as_of_close_utc"]))}</span></span>
  </div>
  {_render_levels(asset)}
  <div>
    <h3>4-stage next-bar forecasts</h3>
    {_render_forecast_table(asset)}
  </div>
  <div>
    <h3>Grounded evidence · {len(asset["citations"])} of top 5</h3>
    {_render_citations(asset)}
  </div>
</article>
"""


def _svg_exchange_leaderboard(exchange_code: str, assets: list[dict[str, Any]]) -> str:
    if not assets:
        return ""
    width = 860.0
    row_height = 28.0
    height = row_height * len(assets) + 34.0
    label_x = 8.0
    mentions_x = 170.0
    mentions_w = 240.0
    sent_mid = 560.0
    sent_half = 115.0
    max_mentions = max(
        (int(asset["social_summary"]["relevant_social_signals"]) for asset in assets),
        default=0,
    ) or 1
    parts = [
        f'<svg class="chart" viewBox="0 0 {width:.0f} {height:.0f}" '
        'role="img" xmlns="http://www.w3.org/2000/svg" '
        f'aria-label="{_esc(exchange_code)} tickers ranked by social mentions and sentiment">',
        f'<text x="{mentions_x:.1f}" y="14" fill="#64748b" font-size="10" '
        'font-family="ui-monospace,monospace">SOCIAL MENTIONS (REL / RAW)</text>',
        f'<text x="{sent_mid:.1f}" y="14" fill="#64748b" font-size="10" '
        'text-anchor="middle" font-family="ui-monospace,monospace">'
        'CONSENSUS SENTIMENT (-1 .. +1)</text>',
        f'<line x1="{sent_mid:.1f}" y1="20" x2="{sent_mid:.1f}" '
        f'y2="{height - 6:.1f}" stroke="#334155" stroke-width="1" />',
    ]
    for index, asset in enumerate(assets):
        y = 24.0 + index * row_height
        social = asset["social_summary"]
        rel_cnt = int(social["relevant_social_signals"])
        raw_cnt = int(social["raw_social_posts"])
        score = social["weighted_sentiment_score"]
        sent_dir = social["sentiment_direction"]
        colour = {"bullish": "#22c55e", "bearish": "#ef4444"}.get(
            sent_dir, "#94a3b8"
        )
        bar_len = max((rel_cnt / max_mentions) * mentions_w, 2.0 if rel_cnt else 0.0)
        parts.append(
            f'<text x="{label_x:.1f}" y="{y + 14:.1f}" fill="#e2e8f0" '
            f'font-size="11.5" font-family="ui-monospace,monospace">'
            f'#{int(asset["exchange_rank"])} {_esc(asset["symbol"])}</text>'
        )
        parts.append(
            f'<rect x="{mentions_x:.1f}" y="{y + 3:.1f}" width="{mentions_w:.1f}" '
            'height="15" fill="#16233d" rx="3" />'
        )
        if bar_len > 0:
            parts.append(
                f'<rect x="{mentions_x:.1f}" y="{y + 3:.1f}" width="{bar_len:.2f}" '
                'height="15" fill="#38bdf8" rx="3" />'
            )
        parts.append(
            f'<text x="{mentions_x + mentions_w + 8:.1f}" y="{y + 14:.1f}" '
            f'fill="#cbd5e1" font-size="10.5" font-family="ui-monospace,monospace">'
            f'{rel_cnt}/{raw_cnt}</text>'
        )
        parts.append(
            f'<rect x="{sent_mid - sent_half:.1f}" y="{y + 3:.1f}" '
            f'width="{sent_half * 2:.1f}" height="15" fill="#16233d" rx="3" />'
        )
        if score is not None:
            clamped = max(-1.0, min(1.0, float(score)))
            mag = max(abs(clamped) * sent_half, 1.5 if clamped != 0 else 0.0)
            rx = sent_mid if clamped >= 0 else sent_mid - mag
            if mag > 0:
                parts.append(
                    f'<rect x="{rx:.2f}" y="{y + 3:.1f}" width="{mag:.2f}" '
                    f'height="15" fill="{colour}" rx="2" />'
                )
            sent_label = f"{score:+.3f} {sent_dir}"
        else:
            sent_label = "— neutral"
        parts.append(
            f'<text x="{sent_mid + sent_half + 10:.1f}" y="{y + 14:.1f}" '
            f'fill="{colour}" font-size="10.5" font-family="ui-monospace,monospace">'
            f"{_esc(sent_label)}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _render_exchange_leaderboard(exchange_code: str, assets: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for asset in assets:
        social = asset["social_summary"]
        forecast = asset["predictions"]["interaction"]
        spot = float(forecast["current_price"])
        pred_next = float(forecast["pred_price_next"])
        delta = (pred_next / spot - 1.0) * 100.0 if spot else 0.0
        score = social["weighted_sentiment_score"]
        sent_dir = social["sentiment_direction"]
        sent_class = {"bullish": "dir-bullish", "bearish": "dir-bearish"}.get(
            sent_dir, "dir-neutral"
        )
        side = forecast["position_side"]
        side_class = {"long": "dir-bullish", "short": "dir-bearish"}.get(
            side, "dir-neutral"
        )
        followers = (
            f"{social['max_author_followers']:,}"
            if social["max_author_followers"] is not None
            else "—"
        )
        rows.append(
            "<tr>"
            f'<td class="mono">#{int(asset["exchange_rank"])}</td>'
            f'<td class="mono"><b>{_esc(asset["symbol"])}</b></td>'
            f"<td>{_esc(asset['name_en'])}</td>"
            f'<td class="num mono">{social["relevant_social_signals"]} / {social["raw_social_posts"]}</td>'
            f'<td class="num mono">{social["relevant_news_signals"]}</td>'
            f'<td class="num mono {sent_class}">{"—" if score is None else f"{score:+.3f}"}</td>'
            f'<td class="{sent_class}">{_esc(sent_dir)} '
            f'<span class="sub mono">({social["bullish_count"]}/{social["bearish_count"]}/{social["neutral_count"]})</span></td>'
            f'<td class="mono">{social["causal_likes"]:,}L · {social["causal_views"]:,}V · {followers}F</td>'
            f'<td class="num mono">{_esc(_fmt_price(spot))} → {_esc(_fmt_price(pred_next))} '
            f'<span class="{side_class}">({delta:+.2f}%)</span></td>'
            f'<td class="{side_class}">{_esc(side)} {forecast["position_size"]:.2f}</td>'
            "</tr>"
        )
    return f"""
<div class="card">
  <h2>{_esc(exchange_code)} sentiment &amp; social leaderboard</h2>
  <p class="sub">Sorted per exchange by relevant social mentions (descending), weighted sentiment strength and direction. Mentions &amp; weighted sentiment use archival publication time (<span class="mono">published_at ≤ as_of_close_utc</span>; live LLM backfill ran 11:41–11:46Z). Mutable engagement counts only rows with <span class="mono">scraped_at ≤ as_of_close_utc</span>; multi-ticker Telegram alerts count per matched ticker and Naver omits follower counts.</p>
  {_svg_exchange_leaderboard(exchange_code, assets)}
  <div class="scroll" style="margin-top:12px"><table class="tbl"><thead><tr>
    <th>Rank</th><th>Ticker</th><th>Asset</th><th>Social (rel/raw)</th>
    <th>News</th><th>Weighted sent.</th><th>Direction (B/S/N)</th>
    <th>Causal eng.</th><th>Spot → P̂ n+1 (Δ)</th><th>Model Pos</th>
  </tr></thead><tbody>{''.join(rows)}</tbody></table></div>
</div>
"""


def _render_asset_grid(assets: list[dict[str, Any]]) -> str:
    return "".join(_render_asset_card(asset) for asset in assets)


def _render_ablation_table(scope: str, stages: dict[str, Any]) -> str:
    header = "".join(f"<th>{_esc(METRIC_LABELS[key])}</th>" for key in METRIC_KEYS)
    body: list[str] = []
    for stage, evaluation in stages.items():
        metrics = evaluation["metrics"][scope]
        cells = "".join(
            f'<td class="num mono">{_esc(_fmt_metric(key, metrics[key]))}</td>'
            for key in METRIC_KEYS
        )
        body.append(
            f"<tr><td>{_esc(STAGE_LABELS.get(stage, stage))}</td>"
            f'<td class="num mono">{int(metrics["n_rows"])}</td>'
            f"{cells}</tr>"
        )
    return (
        '<div class="scroll"><table class="tbl"><thead><tr>'
        "<th>Stage</th><th>OOS rows</th>"
        f"{header}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def _render_ablation(ablation: dict[str, Any]) -> str:
    note = ablation["matched_sentiment_note"]
    note_html = f"""
<div class="note">
  <b>Honest matched-window note.</b> Stage 3–4 sentiment ablations are evaluated on
  <b>{note["n_rows"]} pooled OOS rows</b> ({note["bars_per_asset"]} hourly bars per ticker,
  ≈{note["approx_trading_days"]} trading days) since
  <span class="mono">{_esc(_fmt_utc(note["window_start_utc"]))}</span>, not on the full
  multi-month history used by the technical stages.
  <ul>
    <li>Every traded bar is charged <b>{note["cost_bps"]:g} bps</b> of one-way cost on
      turnover; hourly rebalancing makes that drag material.</li>
    <li>Directional accuracy and IC on this window carry wide confidence intervals and
      should not be read as a stable out-of-sample edge.</li>
    <li>The forecast table below is a live forward extrapolation, not a backtest result.</li>
  </ul>
</div>"""

    importance = _svg_feature_importance(
        [(name, value) for name, value in ablation["interaction_feature_importances"]]
    )

    tables: list[str] = []
    regime_order = (
        ("full_history", "Full history · technical stages"),
        ("matched_sentiment", "Matched sentiment window · all four stages"),
    )
    for regime, title in regime_order:
        tables.append(f"<h2>{_esc(title)}</h2>")
        for scope in METRIC_SCOPES:
            tables.append(f"<h3>{_esc(SCOPE_LABELS[scope])}</h3>")
            tables.append(_render_ablation_table(scope, ablation["regimes"][regime]))

    return f"""
{note_html}
<div class="card">
  <h2>Stage 4 interaction · top feature importances</h2>
  <p class="sub">LightGBM split-gain shares from the matched-window interaction model.</p>
  {importance}
</div>
<div class="card">{''.join(tables)}</div>
"""


def _require_field(mapping: dict[str, Any], key: str, label: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise ValueError(f"{label} is missing required field {key!r}.")
    return mapping[key]


def _render_golden_eval(golden: dict[str, Any]) -> str:
    selected = _require_field(golden, "selected_model", "golden_eval")
    dataset = _require_field(golden, "dataset", "golden_eval")
    overall = _require_field(selected, "overall", "selected_model")
    dev = _require_field(selected, "dev", "selected_model")
    held = _require_field(selected, "held_out", "selected_model")

    def row(
        label: str,
        metrics: dict[str, Any],
        required: tuple[str, ...],
    ) -> str:
        for field in required:
            _require_field(metrics, field, f"selected_model.{label}")
        direction = metrics.get("direction_accuracy")
        off_topic = metrics.get("off_topic_accuracy")
        price_recall = metrics.get("price_recall")
        return (
            "<tr>"
            f"<td>{_esc(label)}</td>"
            f'<td class="num mono">{_esc(metrics["items"])}</td>'
            f'<td class="num mono">{_esc(metrics["parsed"])}</td>'
            f'<td class="num mono">{_esc(_fmt_percent(metrics["schema_parse_rate"]))}</td>'
            f'<td class="num mono">{_esc(_fmt_percent(direction))}</td>'
            f'<td class="num mono">{_esc(_fmt_percent(off_topic))}</td>'
            f'<td class="num mono">{_esc(_fmt_percent(price_recall))}</td>'
            "</tr>"
        )

    table = (
        '<div class="scroll"><table class="tbl"><thead><tr>'
        "<th>Split</th><th>Items</th><th>Parsed</th><th>Schema parse</th>"
        "<th>Direction</th><th>Off-topic</th><th>Price recall</th>"
        f"</tr></thead><tbody>"
        f"{row('Overall', overall, ('items', 'parsed', 'schema_parse_rate'))}"
        f"{row('Dev', dev, ('items', 'parsed', 'schema_parse_rate', 'direction_accuracy', 'off_topic_accuracy', 'price_recall'))}"
        f"{row('Held-out', held, ('items', 'parsed', 'schema_parse_rate', 'direction_accuracy', 'off_topic_accuracy'))}"
        "</tbody></table></div>"
    )

    comparison_rows: list[str] = []
    for index, entry in enumerate(_require_field(golden, "model_comparison", "golden_eval")):
        comp_model = _require_field(entry, "model", f"model_comparison[{index}]")
        comp_status = _require_field(entry, "status", f"model_comparison[{index}]")
        metrics = entry.get("metrics") or {}
        overall_metrics = metrics.get("overall", {}) if isinstance(metrics, dict) else {}
        dev_metrics = metrics.get("dev", {}) if isinstance(metrics, dict) else {}
        held_metrics = metrics.get("held_out", {}) if isinstance(metrics, dict) else {}
        note_text = entry.get("note")
        error = entry.get("error")
        if not note_text and isinstance(error, dict):
            note_text = (
                f"HTTP {error.get('http_status')} {error.get('type')}: "
                f"{error.get('message')}"
            )
        comparison_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(comp_model)}</td>'
            f"<td>{_esc(comp_status)}</td>"
            f'<td class="num mono">{_esc(_fmt_percent(overall_metrics.get("schema_parse_rate")))}</td>'
            f'<td class="num mono">{_esc(_fmt_percent(dev_metrics.get("direction_accuracy")))}</td>'
            f'<td class="num mono">{_esc(_fmt_percent(held_metrics.get("direction_accuracy")))}</td>'
            f'<td style="white-space:normal;min-width:260px">{_esc(note_text or "—")}</td>'
            "</tr>"
        )
    comparison_table = (
        '<div class="scroll"><table class="tbl"><thead><tr>'
        "<th>Model</th><th>Status</th><th>Overall parse</th><th>Dev dir.</th>"
        "<th>Held-out dir.</th><th>Note</th>"
        f"</tr></thead><tbody>{''.join(comparison_rows)}</tbody></table></div>"
    )

    prompt_version = _require_field(golden, "prompt_version", "golden_eval")
    ds_items = _require_field(dataset, "items", "golden_eval.dataset")
    ds_dev = _require_field(dataset, "dev", "golden_eval.dataset")
    ds_held = _require_field(dataset, "held_out", "golden_eval.dataset")
    selected_model_name = _require_field(selected, "model", "golden_eval.selected_model")
    return f"""
<div class="card">
  <h2>Golden Eval · extraction quality</h2>
  <p class="sub">Frozen prompt <span class="mono">{_esc(prompt_version)}</span> ·
    fixture <span class="mono">{_esc(ds_items)}</span> items =
    {_esc(ds_dev)} dev + {_esc(ds_held)} held-out.
    Selected: <b>{_esc(selected_model_name)}</b>.</p>
  {table}
  <h3>Model comparison</h3>
  {comparison_table}
  <p class="sub">Held-out items were labelled only after the prompt was frozen.</p>
</div>
"""


def _render_relevance_gate(telemetry: dict[str, Any]) -> str:
    golden = telemetry["golden_eval"]
    gate = golden["relevance_gate"]
    live = telemetry["live"]
    source_rows: list[str] = []
    for entry in live["per_source"]:
        width = max(0.0, min(100.0, entry["share"] * 100.0))
        source_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(entry["source"])}</td>'
            f"<td>{_esc(entry['exchange'])}</td>"
            f'<td class="num mono">{entry["total"]:,}</td>'
            f'<td class="num mono">{entry["relevant"]:,}</td>'
            f'<td class="num mono">{_fmt_percent(entry["share"])}</td>'
            f'<td><div class="meter"><span style="width:{width:.1f}%"></span></div></td>'
            "</tr>"
        )
    mismatch_html = ""
    if telemetry["mismatches"]:
        items = "".join(f"<li>{_esc(item)}</li>" for item in telemetry["mismatches"])
        mismatch_html = (
            '<div class="note"><b>Baseline vs live drift.</b> The golden-eval baseline '
            "was captured earlier, so these counts differ from the live database:"
            f"<ul>{items}</ul></div>"
        )
    gate = _require_field(golden, "relevance_gate", "golden_eval")
    rule = _require_field(gate, "rule", "relevance_gate")
    rationale = _require_field(gate, "rationale", "relevance_gate")
    gate_retained = _require_field(gate, "retained", "relevance_gate")
    gate_total = _require_field(gate, "total_signals", "relevance_gate")
    gate_share = _require_field(gate, "retained_share", "relevance_gate")
    width = max(0.0, min(100.0, live["relevant_share"] * 100.0))
    return f"""
{mismatch_html}
<div class="card">
  <h2>Relevance gate · <span class="mono">{_esc(rule)}</span></h2>
  <p class="sub">{_esc(rationale)}</p>
  <div class="srline" style="margin:10px 0 6px">
    <span><span class="k">live signals</span> <span class="mono">{live["total_signals"]:,}</span></span>
    <span><span class="k">retained</span> <span class="mono">{live["relevant_signals"]:,}</span>
      ({_fmt_percent(live["relevant_share"])})</span>
    <span><span class="k">excluded</span> <span class="mono">{live["excluded_signals"]:,}</span></span>
    <span><span class="k">baseline</span>
      <span class="mono">{_esc(gate_retained)} / {_esc(gate_total)}</span>
      ({_fmt_percent(gate_share)})</span>
  </div>
  <div class="meter" style="height:10px"><span style="width:{width:.1f}%"></span></div>
  <h3>Source-by-source funnel (live DB)</h3>
  <div class="scroll"><table class="tbl"><thead><tr>
    <th>Source</th><th>Exchange</th><th>Signals</th><th>Retained</th><th>Share</th><th></th>
  </tr></thead><tbody>{''.join(source_rows)}</tbody></table></div>
</div>
"""


def _render_backfill(telemetry: dict[str, Any]) -> str:
    golden = telemetry["golden_eval"]
    backfill = golden["extraction_backfill"]
    pass_1 = _require_field(backfill, "pass_1", "extraction_backfill")
    pass_2 = _require_field(backfill, "pass_2", "extraction_backfill")
    final = _require_field(backfill, "final", "extraction_backfill")
    tokens = _require_field(backfill, "token_totals", "extraction_backfill")
    counting_unit = _require_field(
        backfill, "counting_unit", "extraction_backfill"
    )
    for field in ("queued", "extracted", "failed", "failure_types"):
        _require_field(pass_1, field, "extraction_backfill.pass_1")
    for field in ("queued", "recovered", "failed", "note"):
        _require_field(pass_2, field, "extraction_backfill.pass_2")
    for field in ("extracted", "extracted_share"):
        _require_field(final, field, "extraction_backfill.final")
    for field in ("prompt_tokens", "completion_tokens"):
        _require_field(tokens, field, "extraction_backfill.token_totals")
    live = telemetry["live"]
    failure_types = ", ".join(
        f"{entry['error_type']}={entry['count']}"
        for entry in live["failure_types"]
    ) or "—"
    return f"""
<div class="card">
  <h2>Pipeline telemetry · backfill recovery</h2>
  <p class="sub">{_esc(counting_unit)}</p>
  <div class="scroll"><table class="tbl"><thead><tr>
    <th>Pass</th><th>Queued</th><th>Extracted</th><th>Recovered</th><th>Failed</th><th>Notes</th>
  </tr></thead><tbody>
    <tr><td>Pass 1</td><td class="num mono">{_esc(pass_1["queued"])}</td>
      <td class="num mono">{_esc(pass_1["extracted"])}</td><td class="num mono">—</td>
      <td class="num mono">{_esc(pass_1["failed"])}</td>
      <td style="white-space:normal">{_esc(", ".join(f"{k}={v}" for k, v in pass_1["failure_types"].items()))}</td></tr>
    <tr><td>Pass 2</td><td class="num mono">{_esc(pass_2["queued"])}</td>
      <td class="num mono">—</td><td class="num mono">{_esc(pass_2["recovered"])}</td>
      <td class="num mono">{_esc(pass_2["failed"])}</td>
      <td style="white-space:normal">{_esc(pass_2["note"])}</td></tr>
    <tr><td>Final</td><td class="num mono">—</td>
      <td class="num mono">{_esc(final["extracted"])}</td><td class="num mono">—</td>
      <td class="num mono">—</td>
      <td>{_esc(_fmt_percent(final["extracted_share"]))} of signal rows extracted</td></tr>
  </tbody></table></div>
  <div class="srline" style="margin-top:12px">
    <span><span class="k">failed_extractions (live)</span>
      <span class="mono">{live["failed_extractions"]:,}</span></span>
    <span><span class="k">live error types</span> <span class="mono">{_esc(failure_types)}</span></span>
    <span><span class="k">golden prompt tokens</span>
      <span class="mono">{_esc(tokens["prompt_tokens"])}</span></span>
    <span><span class="k">golden completion tokens</span>
      <span class="mono">{_esc(tokens["completion_tokens"])}</span></span>
    <span><span class="k">live tokens</span>
      <span class="mono">{live["prompt_tokens"]:,} / {live["completion_tokens"]:,}</span></span>
  </div>
</div>
"""


def _render_ledger(payload: dict[str, Any]) -> str:
    rows: list[str] = []
    for asset in payload["assets"]:
        for stage, prediction in asset["predictions"].items():
            verified = prediction["verified_at"] is not None
            actual = prediction["actual_price_next"]
            actual_return = prediction["actual_log_return"]
            interval = (
                f'{_fmt_price(prediction["pred_lower"])} – '
                f'{_fmt_price(prediction["pred_upper"])}'
                if prediction["pred_lower"] is not None
                and prediction["pred_upper"] is not None
                else "—"
            )
            side = prediction["position_side"]
            side_class = {"long": "dir-bullish", "short": "dir-bearish"}.get(
                side, "dir-neutral"
            )
            rows.append(
                "<tr>"
                f'<td class="mono">{_esc(asset["symbol"])}</td>'
                f'<td>{_esc(STAGE_LABELS.get(stage, stage))}</td>'
                f'<td class="mono">{_esc(_fmt_utc(prediction["target_bar_open_utc"]))} → '
                f'{_esc(_fmt_utc(prediction["target_bar_close_utc"]))}</td>'
                f'<td class="num mono">{_esc(_fmt_price(prediction["pred_price_next"]))}</td>'
                f'<td class="mono">{_esc(interval)}</td>'
                f'<td class="{side_class}">{_esc(side)}</td>'
                f'<td class="num mono">{prediction["position_size"]:.2f}</td>'
                f'<td class="num mono">{_esc(_fmt_price(actual))}</td>'
                f'<td class="num mono">{_esc(_fmt_percent(actual_return, 3))}</td>'
                f"<td>{_pill(verified)}</td>"
                "</tr>"
            )
    return (
        '<div class="card"><h2>Prediction verification ledger</h2>'
        '<p class="sub">Every live forward forecast written by Slice 4. '
        "A row becomes <b>Verified</b> only when the exact 1h target bar closes and "
        "<span class=\"mono\">verify-predictions</span> reconciles it.</p>"
        '<div class="scroll"><table class="tbl"><thead><tr>'
        "<th>Ticker</th><th>Stage</th><th>Target open (UTC)</th><th>P̂ n+1</th>"
        "<th>80% PI</th><th>Side</th><th>Size</th><th>Actual</th><th>Actual ret</th>"
        f"<th>Status</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></div>"
    )


def _render_telemetry(payload: dict[str, Any]) -> str:
    telemetry = payload["telemetry"]
    live = telemetry["live"]
    golden = telemetry["golden_eval"]
    return f"""
<div class="chips" style="margin:0 0 18px">
  <span class="chip">Golden Eval held-out <b>{_esc(_fmt_percent(golden["selected_model"].get("held_out", {}).get("direction_accuracy")))}</b> direction</span>
  <span class="chip">Live signals <b>{live["total_signals"]:,}</b></span>
  <span class="chip">Gate ≥ 0.5 retains <b>{live["relevant_signals"]:,}</b> ({_fmt_percent(live["relevant_share"])})</span>
  <span class="chip">Failed extractions <b>{live["failed_extractions"]:,}</b></span>
  <span class="chip">Verified forecasts <b>{live["verified_predictions"]}/{sum(len(a["predictions"]) for a in payload["assets"])}</b></span>
</div>
{_render_golden_eval(golden)}
{_render_relevance_gate(telemetry)}
{_render_backfill(telemetry)}
{_render_ledger(payload)}
"""


def render_html_report(payload: dict[str, Any]) -> str:
    """Render one standalone HTML document from a validated payload."""
    by_exchange = payload["universe"]["by_exchange"]
    assets = payload["assets"]
    hkex = [asset for asset in assets if asset["exchange"] == "HKEX"]
    krx = [asset for asset in assets if asset["exchange"] == "KRX"]
    total_predictions = sum(len(asset["predictions"]) for asset in assets)
    verified = sum(
        1
        for asset in assets
        for prediction in asset["predictions"].values()
        if prediction["verified_at"] is not None
    )
    citations = sum(len(asset["citations"]) for asset in assets)
    ablation = payload["ablation"]
    telemetry = payload["telemetry"]
    live = telemetry["live"]
    golden = telemetry["golden_eval"]

    chips = "".join(
        [
            f'<span class="chip">Universe <b>{len(assets)}</b> · '
            f'HKEX {len(by_exchange["HKEX"])} / KRX {len(by_exchange["KRX"])}</span>',
            f'<span class="chip">Forecasts <b>{total_predictions}</b></span>',
            f'<span class="chip">Verified <b>{verified}</b></span>',
            f'<span class="chip">Grounded citations <b>{citations}</b></span>',
            f'<span class="chip">Signals <b>{live["total_signals"]:,}</b> · '
            f'gate-retained <b>{live["relevant_signals"]:,}</b></span>',
            f'<span class="chip">Model <b>{_esc(payload["model_version"])}</b></span>',
        ]
    )

    exchange_cutoffs: list[str] = []
    for code, group in (("KRX", krx), ("HKEX", hkex)):
        closes = sorted({_fmt_utc(asset["as_of_close_utc"]) for asset in group})
        if closes:
            span = closes[0] if len(closes) == 1 else f"{closes[0]}..{closes[-1]}"
            exchange_cutoffs.append(f"{code} {span}")
    ticker_cutoff_summary = " / ".join(exchange_cutoffs) or "—"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HengSeng · HKEX + KRX sentiment price report</title>
<style>{STYLE}</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>HengSeng Sentiment · Per-Exchange Next-Bar Report</h1>
  <div class="sub">Bar &amp; evidence cutoffs <span class="mono">{_esc(ticker_cutoff_summary)}</span> ·
    ablation run cutoff <span class="mono">{_esc(_fmt_utc(ablation["as_of_utc"]))}</span> ·
    sentiment window from <span class="mono">{_esc(_fmt_utc(ablation["sentiment_window_start_utc"]))}</span> ·
    generated <span class="mono">{_esc(_fmt_utc(payload["generated_at_utc"]))}</span> ·
    costs <span class="mono">{ablation["cost_bps"]:g} bps</span></div>
  <div class="chips">{chips}</div>
</header>

<div class="tabs">
  <input type="radio" name="report-section" id="tab-hkex" checked>
  <input type="radio" name="report-section" id="tab-krx">
  <input type="radio" name="report-section" id="tab-ablation">
  <input type="radio" name="report-section" id="tab-telemetry">
  <nav class="tabbar">
    <label for="tab-hkex">HKEX ({len(hkex)})</label>
    <label for="tab-krx">KRX ({len(krx)})</label>
    <label for="tab-ablation">4-Stage Ablation</label>
    <label for="tab-telemetry">Telemetry &amp; Verification</label>
  </nav>

  <section class="panel" id="panel-hkex">
    <p class="sub">Hong Kong Exchanges · {_esc(payload["universe"]["currency_by_exchange"]["HKEX"])} ·
      Asia/Hong_Kong local timestamps on evidence. S/R levels are causal at each ticker's cutoff.</p>
    {_render_exchange_leaderboard("HKEX", hkex)}
    <div class="grid">{_render_asset_grid(hkex)}</div>
  </section>

  <section class="panel" id="panel-krx">
    <p class="sub">Korea Exchange · {_esc(payload["universe"]["currency_by_exchange"]["KRX"])} ·
      Asia/Seoul local timestamps on evidence. S/R levels are causal at each ticker's cutoff.</p>
    {_render_exchange_leaderboard("KRX", krx)}
    <div class="grid">{_render_asset_grid(krx)}</div>
  </section>

  <section class="panel" id="panel-ablation">
    {_render_ablation(ablation)}
  </section>

  <section class="panel" id="panel-telemetry">
    <p class="sub">Golden Eval extraction quality, relevance-gate funnel, backfill recovery
      and the live prediction ledger. Baseline: <span class="mono">{_esc(_require_field(golden, "captured_on", "golden_eval"))}</span>.</p>
    {_render_telemetry(payload)}
  </section>
</div>

<div class="foot">
  Self-contained offline artifact: no external CSS, JavaScript, fonts or CDN requests.
  Prices and returns are model output, not investment advice. All evidence rows satisfy
  <span class="mono">relevance_confidence ≥ 0.5</span> and
  <span class="mono">published_at ≤ as_of_close_utc</span> (live LLM backfill ran
  11:41–11:46Z); unsafe URL schemes are dropped. Mutable engagement counters use
  <span class="mono">scraped_at ≤ as_of_close_utc</span>; multi-ticker Telegram broadcasts
  count per matched ticker and Naver omits follower counts.
</div>
</div>
</body>
</html>
"""


def generate_report(
    conn: duckdb.DuckDBPyConnection,
    *,
    ablation_report_path: Path | str,
    output_path: Path | str = DEFAULT_HTML_REPORT_PATH,
    model_version: str = "v1",
    golden_eval_path: Path | str | None = None,
) -> ReportResult:
    """Build the payload, write the HTML file and return its summary counts."""
    payload = build_report_payload(
        conn,
        ablation_report_path=ablation_report_path,
        golden_eval_path=(
            golden_eval_path if golden_eval_path is not None else DEFAULT_GOLDEN_EVAL_PATH
        ),
        model_version=model_version,
    )
    document = render_html_report(payload)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")

    assets = payload["assets"]
    predictions = sum(len(asset["predictions"]) for asset in assets)
    verified = sum(
        1
        for asset in assets
        for prediction in asset["predictions"].values()
        if prediction["verified_at"] is not None
    )
    citations = sum(len(asset["citations"]) for asset in assets)
    return ReportResult(
        path=destination,
        assets=len(assets),
        predictions=predictions,
        verified=verified,
        citations=citations,
        payload=payload,
    )


__all__ = [
    "DEFAULT_HTML_REPORT_PATH",
    "generate_report",
    "render_html_report",
]
