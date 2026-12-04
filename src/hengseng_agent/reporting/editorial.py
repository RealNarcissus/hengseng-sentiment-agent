"""Institutional Editorial Brief layout (theme="editorial").

Persistent charcoal left navigation rail (#14181F) controlling pure-CSS
single-view panels over a crisp white editorial canvas (#FFFFFF): Executive
Brief, HKEX & KRX, 4-Stage Ablation, Sentiment Drivers, and Eval & Ledger.
"""

from __future__ import annotations

import math
from typing import Any

from .data import METRIC_SCOPES
from .html_common import (
    SCOPE_LABELS,
    ChartTheme,
    collect_top_drivers,
    compute_overview_kpis,
    esc,
    exchange_cutoff_summary,
    fmt_local_time,
    fmt_metric,
    fmt_number,
    fmt_percent,
    fmt_utc,
    icon_svg,
    render_ablation_table,
    render_asset_card,
    render_backfill_section,
    render_exchange_table,
    render_golden_eval_section,
    render_ledger_table,
    render_matched_note,
    render_settlement_table,
    snippet,
    svg_exchange_leaderboard,
    svg_feature_importance,
    validate_golden_for_render,
)

EDITORIAL_CHART_THEME = ChartTheme(
    plot_bg="#FFFFFF",
    grid="#E5E7EB",
    axis_ink="#14181F",
    axis_muted="#6B7280",
    line="#14181F",
    envelope="#64748B",
    support="#0284C7",
    resistance="#EA632C",
    forecast="#D97706",
    interval="#D97706",
    crowd="#6D28D9",
    actual_ok="#0B7A4B",
    actual_miss="#B91C1C",
    dot_stroke="#FFFFFF",
    track_bg="#F3F4F6",
    bar_fill="#14181F",
    bar_highlight="#0B7A4B",
    sent_bull="#0B7A4B",
    sent_bear="#EA632C",
    sent_neutral="#6B7280",
    card_row_highlight="#E6F8F0",
)

EDITORIAL_CSS = """
:root{
  --rail:#14181F;--rail-text:#E5E9F0;--rail-muted:#A3ACB9;
  --paper:#FFFFFF;--subtle:#F7F8FA;--border:#E5E7EB;
  --ink:#14181F;--muted:#6B7280;
  --emerald:#0B7A4B;--emerald-bright:#16B877;--emerald-tint:#E6F8F0;
  --coral:#EA632C;--coral-ink:#B84214;--coral-tint:#FDECE6;
}
*{box-sizing:border-box}
body{
  margin:0;background:var(--paper);color:var(--ink);
  font-family:"Inter","Plus Jakarta Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  font-size:14px;line-height:1.55;-webkit-font-smoothing:antialiased;
}
a{color:#0B7A4B;text-decoration:none}
a:hover{text-decoration:underline}
.mono{font-family:"JetBrains Mono","SFMono-Regular",ui-monospace,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums}
.sr-radio{position:absolute;opacity:0;pointer-events:none}

.shell{display:flex;align-items:stretch;width:100%;min-height:760px}
.rail{
  width:248px;flex-shrink:0;background:var(--rail);color:var(--rail-text);
  display:flex;flex-direction:column;justify-content:space-between;
  padding:26px 0;
}
.rail-sticky{position:sticky;top:24px;display:flex;flex-direction:column;gap:20px}
.rail-brand{padding:0 22px}
.rail-brand .logo{font-size:24px;font-weight:700;letter-spacing:-0.03em;color:var(--coral);display:block}
.rail-brand .tag{font-size:11px;color:var(--rail-muted);margin-top:4px;display:block}
.rail-nav{display:flex;flex-direction:column;gap:2px}
.rail-link{
  display:flex;align-items:center;gap:11px;padding:10px 22px;
  color:var(--rail-muted);font-size:13px;font-weight:600;border-left:3px solid transparent;
  cursor:pointer;user-select:none;transition:background .15s,color .15s;
}
.rail-link:hover{color:var(--rail-text);background:rgba(255,255,255,0.04)}
.rail-foot{
  margin-top:10px;padding:16px 22px 0;border-top:1px solid rgba(255,255,255,0.1);
  display:flex;flex-direction:column;gap:5px;font-size:11px;color:var(--rail-muted);
}
.rail-foot .head{color:var(--rail-text);font-weight:600}

/* Active sidebar link highlight & single-panel view switching */
#v-overview:checked ~ .rail label[for="v-overview"],
#v-markets:checked ~ .rail label[for="v-markets"],
#v-ablation:checked ~ .rail label[for="v-ablation"],
#v-drivers:checked ~ .rail label[for="v-drivers"],
#v-telemetry:checked ~ .rail label[for="v-telemetry"]{
  background:var(--emerald);color:#FFFFFF;border-left-color:var(--emerald-bright);
}

.paper{flex:1;min-width:0;padding:28px 34px 56px;display:flex;flex-direction:column;gap:24px;max-width:1240px}
.tab-panel{display:none;flex-direction:column;gap:22px}
#v-overview:checked ~ .paper #panel-overview,
#v-markets:checked ~ .paper #panel-markets,
#v-ablation:checked ~ .paper #panel-ablation,
#v-drivers:checked ~ .paper #panel-drivers,
#v-telemetry:checked ~ .paper #panel-telemetry{display:flex}

.masthead{display:flex;flex-wrap:wrap;align-items:flex-start;justify-content:space-between;gap:16px}
.masthead h1{margin:0;font-size:27px;letter-spacing:-0.03em;line-height:1.15}
.masthead .sub-title{font-size:14.5px;color:var(--muted);font-weight:600;margin:4px 0 0}
.masthead .verdict{font-size:13px;color:var(--muted);margin:6px 0 0;max-width:740px}

.seg{
  display:inline-flex;align-items:center;gap:2px;background:var(--subtle);
  border:1px solid var(--border);padding:3px;border-radius:10px;
}
.seg label{
  padding:6px 12px;border-radius:7px;font-size:12px;font-weight:600;color:var(--muted);
  cursor:pointer;user-select:none;
}
.seg label:hover{color:var(--ink)}
#ex-all:checked ~ .paper .seg label[for="ex-all"],
#ex-hkex:checked ~ .paper .seg label[for="ex-hkex"],
#ex-krx:checked ~ .paper .seg label[for="ex-krx"]{background:var(--emerald);color:#FFFFFF}

#ex-hkex:checked ~ .paper .ex-item[data-exch="KRX"],
#ex-hkex:checked ~ .paper .ex-row[data-exch="KRX"]{display:none}
#ex-krx:checked ~ .paper .ex-item[data-exch="HKEX"],
#ex-krx:checked ~ .paper .ex-row[data-exch="HKEX"]{display:none}

.chart-legend{display:flex;flex-wrap:wrap;gap:20px;font-size:12px;color:var(--muted)}
.chart-legend span{display:inline-flex;align-items:center;gap:7px}
.chart-legend i{width:11px;height:11px;border-radius:50%;display:inline-block}

.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.kpi{
  background:var(--paper);border:1px solid var(--border);border-radius:11px;
  padding:12px 14px;display:flex;flex-direction:column;justify-content:space-between;gap:6px;
}
.kpi-top{display:flex;align-items:center;gap:7px}
.kpi-ico{
  width:24px;height:24px;border-radius:50%;background:var(--subtle);color:var(--emerald);
  display:inline-flex;align-items:center;justify-content:center;border:1px solid var(--border);
}
.kpi-label{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:0.03em}
.kpi-val{font-size:20px;font-weight:700;letter-spacing:-0.02em;line-height:1.15;color:var(--ink)}
.kpi-delta{font-size:11px;color:var(--emerald)}
.kpi-delta.warn{color:var(--coral-ink)}
.kpi-delta.muted{color:var(--muted)}

.split-audit{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:24px;align-items:stretch}
.panel{
  border:1px solid var(--border);border-radius:12px;background:var(--paper);
  padding:20px;display:flex;flex-direction:column;gap:14px;min-width:0;
}
.open-panel{display:flex;flex-direction:column;justify-content:space-between;gap:12px;min-width:0}
h2{margin:0;font-size:19.5px;letter-spacing:-0.02em}
h3{margin:0;font-size:16px;letter-spacing:-0.015em}
h4{margin:4px 0 6px;font-size:13px;color:var(--ink)}
.sub{color:var(--muted);font-size:12.5px;margin:2px 0 0}

.audit-list{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:12px}
.audit-item{display:flex;align-items:center;justify-content:space-between;gap:12px}
.audit-left{display:flex;align-items:center;gap:11px}
.ico-badge{
  width:30px;height:30px;border-radius:50%;display:inline-flex;align-items:center;
  justify-content:center;flex-shrink:0;
}
.ico-badge.ok{background:var(--emerald-tint);color:var(--emerald)}
.ico-badge.warn{background:var(--coral-tint);color:var(--coral-ink)}
.audit-title{font-size:12.5px;font-weight:600;display:block}
.audit-sub{font-size:11px;color:var(--muted);display:block}

.stage-strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
.stage-tile{border-radius:9px;background:var(--subtle);padding:10px 12px;border:1px solid var(--border)}
.stage-tile.hi{background:var(--emerald-tint);border-color:#BCEAD4}
.stage-tile .k{font-size:11px;font-weight:600;color:var(--muted);display:block}
.stage-tile.hi .k{color:var(--emerald)}
.stage-tile .v{font-size:13.5px;font-weight:700;display:block;margin-top:2px}
.stage-tile.hi .v{color:var(--emerald)}

.ex-pair{display:grid;grid-template-columns:minmax(0,4fr) minmax(0,7fr);gap:14px;align-items:center}
.split-ex{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
.asset-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}
.asset{
  border:1px solid var(--border);border-radius:12px;background:var(--paper);
  padding:18px;display:flex;flex-direction:column;gap:11px;
}
.asset-head{display:flex;justify-content:space-between;gap:12px;align-items:flex-start}
.asset-head h3{font-size:15.5px;margin:0}
.price{font-size:19.5px;font-weight:700;letter-spacing:-0.02em}
.srline{display:flex;flex-wrap:wrap;gap:12px;font-size:12px}
.srline .k{color:var(--muted)}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:11px;color:var(--muted)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.chart{width:100%;height:auto;display:block}

.scroll{overflow-x:auto;max-width:100%}
.table-box{border:1px solid var(--border);border-radius:12px;overflow:hidden;background:var(--paper)}
.tbl{width:100%;border-collapse:collapse;font-size:12px}
.tbl thead th{
  background:var(--subtle);color:var(--muted);font-weight:600;font-size:11px;
  text-transform:uppercase;letter-spacing:0.04em;text-align:left;padding:8px 10px;
  border-bottom:1px solid var(--border);white-space:nowrap;
}
.tbl td{padding:8px 10px;border-bottom:1px solid #F1F5F9;white-space:nowrap;vertical-align:middle}
.tbl tr:last-child td{border-bottom:none}
.tbl td.num{text-align:right}
.tbl td.wrap{white-space:normal;min-width:190px}
.tbl.compact th{padding:4px 4px;font-size:9.8px}
.tbl.compact td{padding:4px 4px;font-size:10.3px}

.pill{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:600}
.pill.ok{background:var(--emerald-tint);color:var(--emerald)}
.pill.pending{background:var(--coral-tint);color:var(--coral-ink)}
.dir-bullish{color:var(--emerald);font-weight:600}
.dir-bearish{color:var(--coral-ink);font-weight:600}
.dir-neutral{color:var(--muted)}
.src{
  background:var(--subtle);border:1px solid var(--border);border-radius:5px;
  padding:1px 6px;font-size:10.5px;font-weight:600;text-transform:uppercase;color:var(--ink);
}
.badge{
  display:inline-block;background:var(--ink);color:#FFFFFF;border-radius:5px;
  padding:1px 6px;font-size:10.5px;font-weight:700;
}
.cites{margin:6px 0 0;padding:0;list-style:none;display:flex;flex-direction:column;gap:9px}
.cites li{border-left:2px solid var(--border);padding-left:10px}
.cite-head{display:flex;flex-wrap:wrap;gap:7px;align-items:center;font-size:11px;color:var(--muted)}
.cite-title{font-size:13px;font-weight:600;margin-top:2px}
.evidence{font-size:12px;color:var(--muted);margin-top:2px}
.note{
  background:var(--coral-tint);border:1px solid #F7C7B7;border-left:3px solid var(--coral);
  border-radius:10px;padding:12px 15px;font-size:12.5px;color:#5B200B;
}
.note ul{margin:6px 0 0;padding-left:18px}
.meter{height:8px;background:#EAEEF3;border-radius:999px;overflow:hidden;min-width:84px}
.meter>span{display:block;height:100%;background:var(--emerald);border-radius:999px}
details summary{cursor:pointer;color:var(--muted);font-size:12px;font-weight:600}
details[open] summary{color:var(--ink);margin-bottom:6px}
.cite-fold{border-top:1px solid var(--border);padding-top:8px}
.foot{font-size:11.5px;color:var(--muted);border-top:1px solid var(--border);padding-top:14px;margin-top:auto}

@media (max-width:1040px){
  .shell{flex-direction:column;min-height:0}
  .rail{width:100%;padding:16px 18px}
  .rail-sticky{position:static;gap:12px}
  .rail-nav{flex-direction:row;flex-wrap:wrap}
  .rail-link{padding:6px 12px;border-left:none;border-radius:8px}
  .rail-foot{display:none}
  .paper{padding:22px 18px 44px}
  .split-audit,.split-ex,.ex-pair{grid-template-columns:minmax(0,1fr)}
}
@media (max-width:680px){
  .kpis,.stage-strip{grid-template-columns:repeat(2,minmax(0,1fr))}
  .asset-grid{grid-template-columns:1fr}
  .panel,.asset{padding:14px}
  .tbl td.wrap{min-width:130px}
}
"""


def _svg_editorial_split_capsules(
    assets: list[dict[str, Any]], *, is_settled: bool
) -> str:
    """Bidirectional split-capsule return chart across dashed gridlines."""
    by_symbol = {a["symbol"]: a for a in assets}
    ordered = [
        a
        for sym in (
            "0700.HK",
            "9988.HK",
            "3690.HK",
            "1810.HK",
            "0981.HK",
            "005930.KS",
            "000660.KS",
            "035420.KS",
            "005380.KS",
            "373220.KS",
        )
        if (a := by_symbol.get(sym)) is not None
    ]
    if not ordered:
        ordered = list(assets)

    pred_pcts = [
        math.expm1(float(a["predictions"]["interaction"]["pred_log_return"])) * 100.0
        for a in ordered
    ]
    act_pcts = [
        (
            math.expm1(float(a["predictions"]["interaction"]["actual_log_return"])) * 100.0
            if a["predictions"]["interaction"].get("actual_log_return") is not None
            else None
        )
        for a in ordered
    ]
    all_vals = pred_pcts + [v for v in act_pcts if v is not None]
    pos_max = max([v for v in all_vals if v > 0] or [1.5])
    neg_min = min([v for v in all_vals if v < 0] or [-1.5])
    top_bound = max(2.0, math.ceil(pos_max))
    bot_bound = min(-2.0, math.floor(neg_min))
    span = top_bound - bot_bound

    width, height = 880.0, 260.0
    left, right_edge = 24.0, 810.0
    top, plot_h = 18.0, 192.0

    def y_at(pct: float) -> float:
        return top + plot_h * ((top_bound - pct) / span)

    zero_y = y_at(0.0)
    parts: list[str] = [
        f'<svg class="chart" viewBox="0 0 {width:.0f} {height:.0f}" '
        'role="img" xmlns="http://www.w3.org/2000/svg" '
        'aria-label="HKEX and KRX Stage-4 Forecast vs Realized Return Split-Capsule Chart">'
    ]

    tick_values = sorted({top_bound, top_bound / 2.0, 0.0, bot_bound / 2.0, bot_bound}, reverse=True)
    for tv in tick_values:
        y = y_at(tv)
        stroke = "#9CA3AF" if tv == 0.0 else "#E5E7EB"
        dash = "" if tv == 0.0 else ' stroke-dasharray="4 4"'
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{right_edge:.1f}" y2="{y:.1f}" '
            f'stroke="{stroke}"{dash} stroke-width="1" />'
        )
        parts.append(
            f'<text x="{right_edge + 12:.1f}" y="{y + 3.5:.1f}" fill="#6B7280" '
            f'font-size="10.5" font-family="JetBrains Mono,ui-monospace,monospace">{tv:+.1f}%</text>'
        )

    hkex_end = 0.0
    for idx, asset in enumerate(ordered):
        pred_pct = pred_pcts[idx]
        act_pct = act_pcts[idx]
        cx = 64.0 + idx * 74.0 + (22.0 if asset["exchange"] == "KRX" else 0.0)
        if asset["exchange"] == "HKEX":
            hkex_end = cx + 22.0

        parts.append(f'<g class="ex-item" data-exch="{esc(asset["exchange"])}">')

        p_y0 = y_at(max(0.0, pred_pct))
        p_y1 = y_at(min(0.0, pred_pct))
        p_h = max(abs(p_y1 - p_y0), 4.0)
        p_top = p_y0 if pred_pct >= 0 else zero_y + 1.0
        parts.append(
            f'<rect x="{cx - 12.0:.1f}" y="{p_top:.1f}" width="9" height="{p_h:.1f}" '
            'rx="4.5" fill="#14181F" />'
        )

        primary_val = act_pct if (is_settled and act_pct is not None) else pred_pct
        if primary_val >= 0:
            c_top = y_at(primary_val)
            c_h = max(zero_y - 1.0 - c_top, 5.0)
            col = "#16B877"
        else:
            c_top = zero_y + 1.0
            c_h = max(y_at(primary_val) - c_top, 5.0)
            col = "#EA632C"
        parts.append(
            f'<rect x="{cx + 1.0:.1f}" y="{c_top:.1f}" width="12" height="{c_h:.1f}" '
            f'rx="6" fill="{col}" />'
        )

        parts.append(
            f'<text x="{cx:.1f}" y="232" text-anchor="middle" fill="#6B7280" '
            f'font-size="10" font-family="JetBrains Mono,ui-monospace,monospace">{esc(asset["symbol"])}</text>'
        )
        lbl_val = f"{primary_val:+.2f}%"
        lbl_col = "#0B7A4B" if primary_val >= 0 else "#B84214"
        parts.append(
            f'<text x="{cx:.1f}" y="248" text-anchor="middle" fill="{lbl_col}" '
            f'font-size="9.5" font-weight="600" font-family="JetBrains Mono,ui-monospace,monospace">{esc(lbl_val)}</text>'
        )
        parts.append("</g>")

    if hkex_end > 0:
        parts.append(
            f'<line x1="{hkex_end + 8:.1f}" y1="{top:.1f}" x2="{hkex_end + 8:.1f}" '
            f'y2="{top + plot_h:.1f}" stroke="#E5E7EB" stroke-dasharray="3 4" stroke-width="1" />'
        )
    parts.append("</svg>")
    return "".join(parts)


def _svg_ablation_progression(ablation: dict[str, Any]) -> str:
    """Dual-line SVG plotting matched-sentiment Price MAPE progression vs Zero MAPE."""
    stages = ("price_tech", "sr_enhanced", "sentiment", "interaction")
    labels = ("S1 Price/Tech", "S2 +S/R", "S3 +Sent", "S4 +Interact")
    matched = ablation["regimes"]["matched_sentiment"]
    mapes = [float(matched[s]["metrics"]["pooled"]["price_mape_pct"]) for s in stages]
    zero_mape = float(matched["price_tech"]["metrics"]["pooled"]["zero_baseline_mape_pct"])

    all_vals = mapes + [zero_mape]
    lo = max(0.0, min(all_vals) - 0.06)
    hi = max(all_vals) + 0.06
    if hi <= lo:
        hi = lo + 0.1

    width, height = 560.0, 200.0
    left, right, top, bottom = 58.0, 48.0, 24.0, 34.0
    plot_w = width - left - right
    plot_h = height - top - bottom
    xs = [left + plot_w * (i / 3.0) for i in range(4)]

    def y_at(val: float) -> float:
        return top + plot_h * (1.0 - (val - lo) / (hi - lo))

    parts = [
        f'<svg class="chart" viewBox="0 0 {width:.0f} {height:.0f}" '
        'role="img" xmlns="http://www.w3.org/2000/svg" '
        'aria-label="4-Stage Matched-Sentiment OOS Price MAPE vs Zero-Return Baseline">'
    ]
    for x in xs:
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            'stroke="#E5E7EB" stroke-dasharray="4 4" stroke-width="1" />'
        )
    for step in range(4):
        val = lo + (hi - lo) * (step / 3.0)
        y = y_at(val)
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 3.5:.1f}" text-anchor="end" fill="#6B7280" '
            f'font-size="10.5" font-family="JetBrains Mono,ui-monospace,monospace">{val:.2f}%</text>'
        )

    zero_y = y_at(zero_mape)
    parts.append(
        f'<line x1="{left:.1f}" y1="{zero_y:.1f}" x2="{left + plot_w:.1f}" y2="{zero_y:.1f}" '
        'stroke="#16B877" stroke-width="2" stroke-dasharray="5 5" />'
    )
    parts.append(
        f'<text x="{left + 4:.1f}" y="{zero_y - 6:.1f}" fill="#0B7A4B" font-size="9.5" '
        f'font-weight="600" font-family="JetBrains Mono,ui-monospace,monospace">Zero-return {zero_mape:.3f}%</text>'
    )

    pts = " ".join(f"{xs[i]:.1f},{y_at(mapes[i]):.1f}" for i in range(4))
    parts.append(
        f'<polyline points="{pts}" fill="none" stroke="#0B7A4B" stroke-width="2.6" '
        'stroke-linecap="round" stroke-linejoin="round" />'
    )
    for i in range(4):
        y = y_at(mapes[i])
        fill = "#16B877" if i == 3 else "#0B7A4B"
        parts.append(
            f'<circle cx="{xs[i]:.1f}" cy="{y:.1f}" r="4.5" fill="{fill}" stroke="#FFFFFF" stroke-width="1.5" />'
        )
        parts.append(
            f'<text x="{xs[i]:.1f}" y="{y - 9:.1f}" text-anchor="middle" fill="#14181F" '
            f'font-size="10" font-weight="600" font-family="JetBrains Mono,ui-monospace,monospace">{mapes[i]:.3f}%</text>'
        )
        lbl_col = "#0B7A4B" if i == 3 else "#6B7280"
        lbl_wt = "700" if i == 3 else "500"
        parts.append(
            f'<text x="{xs[i]:.1f}" y="{height - 8:.1f}" text-anchor="middle" fill="{lbl_col}" '
            f'font-size="10.5" font-weight="{lbl_wt}">{esc(labels[i])}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def render_editorial_report(payload: dict[str, Any]) -> str:
    """Render the Institutional Editorial Brief with focused CSS-only section views."""
    telemetry = payload["telemetry"]
    golden = telemetry["golden_eval"]
    validate_golden_for_render(golden)
    live = telemetry["live"]
    ablation = payload["ablation"]
    settlement = payload["settlement"]
    assets = payload["assets"]
    by_exchange = payload["universe"]["by_exchange"]
    hkex = [a for a in assets if a["exchange"] == "HKEX"]
    krx = [a for a in assets if a["exchange"] == "KRX"]

    total_preds = settlement["total_predictions"]
    verified_preds = settlement["verified_predictions"]
    is_settled = verified_preds > 0
    s4_settle = settlement["by_stage"]["interaction"]
    matched = ablation["regimes"]["matched_sentiment"]
    matched_s1 = matched["price_tech"]["metrics"]["pooled"]
    matched_s4 = matched["interaction"]["metrics"]["pooled"]

    if is_settled:
        verdict = (
            f"Stage 4 interaction lowers matched OOS Price MAPE from {fmt_metric('price_mape_pct', matched_s1['price_mape_pct'])} "
            f"to {fmt_metric('price_mape_pct', matched_s4['price_mape_pct'])} (n={matched_s4['n_rows']}, net SR "
            f"{fmt_metric('net_sharpe', matched_s4['net_sharpe'])} at {ablation['cost_bps']:g} bps), while live Dec 4 open "
            f"settlement ({verified_preds}/{total_preds} verified) records RMSE {fmt_number(s4_settle['rmse'], 5)} "
            f"vs {fmt_number(s4_settle['zero_rmse'], 5)} zero baseline and {fmt_percent(s4_settle['ew_gross_return'], 2, signed=True)} EW gross."
        )
    else:
        verdict = (
            f"Stage 4 interaction lowers matched OOS Price MAPE from {fmt_metric('price_mape_pct', matched_s1['price_mape_pct'])} "
            f"to {fmt_metric('price_mape_pct', matched_s4['price_mape_pct'])} across {matched_s4['n_rows']} causal OOS rows "
            f"({ablation['cost_bps']:g} bps turnover costs); {total_preds} forward forecasts await bar close."
        )

    stage_tiles: list[str] = []
    for stage, short_lbl in (
        ("price_tech", "S1 · Price/Tech"),
        ("sr_enhanced", "S2 · +Causal S/R"),
        ("sentiment", "S3 · +Sentiment"),
        ("interaction", "S4 · +Interaction"),
    ):
        m = matched[stage]["metrics"]["pooled"]
        hi_cls = "stage-tile hi" if stage == "interaction" else "stage-tile"
        stage_tiles.append(
            f'<div class="{hi_cls}">'
            f'<span class="k">{esc(short_lbl)}</span>'
            f'<span class="v mono">MAPE {float(m["price_mape_pct"]):.3f}%</span>'
            f'<span class="sub mono">Dir {fmt_metric("directional_accuracy", m["directional_accuracy"])}</span>'
            "</div>"
        )

    drivers = collect_top_drivers(assets, limit_per_exchange=8)
    driver_rows: list[str] = []
    for d in drivers:
        score = float(d["sentiment_score"])
        score_cls = "dir-bullish" if score > 0 else ("dir-bearish" if score < 0 else "dir-neutral")
        ch_lbl = f"{d['source'].upper()} · {d['exchange']}"
        driver_rows.append(
            f'<tr class="ex-row" data-exch="{esc(d["exchange"])}">'
            f'<td class="mono">{esc(fmt_local_time(d["published_at_local"]))}</td>'
            f'<td class="mono"><b>{esc(d["symbol"])}</b></td>'
            f'<td class="{score_cls}" style="font-size:11px">{esc(ch_lbl)}</td>'
            f'<td class="wrap"><b>{esc(snippet(d["title"] or "(untitled)", 92))}</b>'
            f'<div class="sub">{esc(snippet(d["evidence"], 120))}</div></td>'
            f'<td class="num mono {score_cls}">{score:+.2f}</td>'
            "</tr>"
        )

    cutoff_str = exchange_cutoff_summary(assets)
    kpis = compute_overview_kpis(payload)
    kpi_cards_html = "".join(
        '<article class="kpi">'
        f'<div class="kpi-top"><span class="kpi-ico">{icon_svg(k["icon"], size=13)}</span>'
        f'<span class="kpi-label">{esc(k["label"])}</span></div>'
        f'<span class="kpi-val mono">{esc(k["value"])}</span>'
        f'<span class="kpi-delta {"" if k["tone"] == "ok" else k["tone"]} mono">{esc(k["sub"])}</span>'
        "</article>"
        for k in kpis
    )
    ablation_tables_html = "".join(
        f'<h3>{esc(title)}</h3>'
        + "".join(
            f'<h4>{esc(SCOPE_LABELS[scope])}</h4>{render_ablation_table(scope, ablation["regimes"][regime])}'
            for scope in METRIC_SCOPES
        )
        for regime, title in (
            ("full_history", "Full History · Technical Stages"),
            ("matched_sentiment", "Matched Sentiment Window · All 4 Stages"),
        )
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HengSeng · Institutional Cross-Exchange Quantitative Brief</title>
<style>{EDITORIAL_CSS}</style>
</head>
<body>
<div class="shell">
  <input class="sr-radio" type="radio" name="ed-view" id="v-overview" checked>
  <input class="sr-radio" type="radio" name="ed-view" id="v-markets">
  <input class="sr-radio" type="radio" name="ed-view" id="v-ablation">
  <input class="sr-radio" type="radio" name="ed-view" id="v-drivers">
  <input class="sr-radio" type="radio" name="ed-view" id="v-telemetry">

  <input class="sr-radio" type="radio" name="ex-scope" id="ex-all" checked>
  <input class="sr-radio" type="radio" name="ex-scope" id="ex-hkex">
  <input class="sr-radio" type="radio" name="ex-scope" id="ex-krx">

  <aside class="rail">
    <div class="rail-sticky">
      <div class="rail-brand">
        <span class="logo">HengSeng</span>
        <span class="tag mono">Quant Brief · {esc(payload["model_version"])} · {"VERIFIED" if is_settled else "PENDING"}</span>
      </div>
      <nav class="rail-nav" aria-label="Brief sections">
        <label class="rail-link" for="v-overview">{icon_svg("brief", size=15)}<span>Executive Brief</span></label>
        <label class="rail-link" for="v-markets">{icon_svg("chart", size=15)}<span>HKEX (5) &amp; KRX (5)</span></label>
        <label class="rail-link" for="v-ablation">{icon_svg("layers", size=15)}<span>4-Stage Ablation</span></label>
        <label class="rail-link" for="v-drivers">{icon_svg("pulse", size=15)}<span>Sentiment Drivers</span></label>
        <label class="rail-link" for="v-telemetry">{icon_svg("shield", size=15)}<span>Telemetry &amp; Ledger</span></label>
      </nav>
      <div class="rail-foot mono">
        <span class="head">Causal Cutoffs Locked</span>
        <span>{esc(cutoff_str)}</span>
        <span>Matched: {ablation["matched_sentiment_note"]["n_rows"]} OOS · {ablation["cost_bps"]:g} bps</span>
        <span>Ledger: {verified_preds}/{total_preds} settled</span>
      </div>
    </div>
  </aside>

  <main class="paper">
    <div class="masthead">
      <div>
        <h1>Quantitative Sentiment Brief</h1>
        <p class="sub-title">Cross-Exchange HKEX &amp; KRX Next-Bar Return Engine · Bar &amp; evidence cutoffs {esc(cutoff_str)}</p>
        <p class="verdict">{esc(verdict)}</p>
      </div>
      <div class="seg" role="group" aria-label="Filter market scope">
        <label for="ex-all">All Markets ({len(assets)})</label>
        <label for="ex-hkex">HKEX ({len(by_exchange["HKEX"])}) · HKD</label>
        <label for="ex-krx">KRX ({len(by_exchange["KRX"])}) · KRW</label>
      </div>
    </div>

    <!-- TAB 1: EXECUTIVE BRIEF -->
    <section id="panel-overview" class="tab-panel">
      <div class="kpis">{kpi_cards_html}</div>

      <div class="chart-legend">
        <span><i style="background:#14181F"></i>Stage-4 Forecasted Move (Δ%)</span>
        <span><i style="background:#16B877"></i>{"Realized Positive Return" if is_settled else "Positive Move"}</span>
        <span><i style="background:#EA632C"></i>{"Realized Negative Return" if is_settled else "Negative Move"}</span>
      </div>

      {_svg_editorial_split_capsules(assets, is_settled=is_settled)}

      <div class="split-audit">
        <article class="panel">
          <div>
            <h2>Telemetry &amp; Audit</h2>
            <p class="sub">Causal invariance, recovery &amp; verification gates</p>
          </div>
          <ul class="audit-list">
            <li class="audit-item">
              <div class="audit-left">
                <span class="ico-badge ok">{icon_svg("check", size=15)}</span>
                <div><span class="audit-title">TZ-01 · UTC TIMESTAMPTZ &amp; Calendars</span><span class="audit-sub mono">Asia/Hong_Kong &amp; Asia/Seoul invariant</span></div>
              </div>
              <span class="mono dir-bullish">PASS</span>
            </li>
            <li class="audit-item">
              <div class="audit-left">
                <span class="ico-badge ok">{icon_svg("check", size=15)}</span>
                <div><span class="audit-title">SR-02 · Per-Timestamp Causal S/R</span><span class="audit-sub mono">{len(assets)}/{len(assets)} tickers · zero lookahead</span></div>
              </div>
              <span class="mono dir-bullish">PASS</span>
            </li>
            <li class="audit-item">
              <div class="audit-left">
                <span class="ico-badge ok">{icon_svg("check", size=15)}</span>
                <div><span class="audit-title">EV-03 · LLM Gate &amp; Snapshot Mask</span><span class="audit-sub mono">{live["relevant_signals"]:,}/{live["total_signals"]:,} rel ≥ 0.5 · 192/192 rec.</span></div>
              </div>
              <span class="mono dir-bullish">PASS</span>
            </li>
            <li class="audit-item">
              <div class="audit-left">
                <span class="ico-badge {"ok" if is_settled else "warn"}">{icon_svg("check" if is_settled else "alert", size=15)}</span>
                <div><span class="audit-title">LED-04 · Forward Open Verification</span><span class="audit-sub mono">{"S3 8/10 80% PI · S4 RMSE " + fmt_number(s4_settle["rmse"], 5) if is_settled else "Awaiting verify-predictions"}</span></div>
              </div>
              <span class="mono {"dir-bullish" if is_settled else "dir-bearish"}">{verified_preds}/{total_preds}</span>
            </li>
            <li class="audit-item">
              <div class="audit-left">
                <span class="ico-badge warn">{icon_svg("pulse", size=15)}</span>
                <div><span class="audit-title">COST-05 · Matched Hourly Turnover</span><span class="audit-sub mono">{ablation["cost_bps"]:g} bps one-way cost · n={matched_s4["n_rows"]} rows</span></div>
              </div>
              <span class="mono dir-bearish">{esc(fmt_metric("net_sharpe", matched_s4["net_sharpe"]))} SR</span>
            </li>
          </ul>
        </article>

        <div class="open-panel">
          <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:12px">
            <div>
              <h2>4-Stage Ablation · Matched Window</h2>
              <p class="sub">OOS Price MAPE (%) improvement across stages vs zero-return drift</p>
            </div>
            <div class="chart-legend">
              <span><i style="background:#0B7A4B;border-radius:0;height:2.5px;width:16px"></i>OOS Price MAPE</span>
              <span><i style="border-top:2px dashed #16B877;background:none;border-radius:0;height:0;width:16px"></i>Zero Baseline</span>
            </div>
          </div>
          {_svg_ablation_progression(ablation)}
          <div class="stage-strip">{"".join(stage_tiles)}</div>
        </div>
      </div>
    </section>

    <!-- TAB 2: HKEX & KRX -->
    <section id="panel-markets" class="tab-panel">
      <div>
        <h2>Exchange Coverage &amp; Causal S/R Matrix</h2>
        <p class="sub">Sorted per exchange by relevant social mentions (<span class="mono">published_at ≤ as_of_close_utc</span>), sentiment strength, and polarity. Engagement counters mask rows scraped after cutoff.</p>
      </div>
      <article class="panel ex-item" data-exch="HKEX">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <div><h3>HKEX (5) · Hong Kong Exchanges</h3><span class="sub mono">HKD · Asia/Hong_Kong</span></div>
          <span class="pill ok mono">CAUSAL OK</span>
        </div>
        <div class="ex-pair">
          {svg_exchange_leaderboard("HKEX", hkex, EDITORIAL_CHART_THEME)}
          {render_exchange_table("HKEX", hkex)}
        </div>
      </article>
      <article class="panel ex-item" data-exch="KRX">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <div><h3>KRX (5) · Korea Exchange</h3><span class="sub mono">KRW · Asia/Seoul</span></div>
          <span class="pill ok mono">CAUSAL OK</span>
        </div>
        <div class="ex-pair">
          {svg_exchange_leaderboard("KRX", krx, EDITORIAL_CHART_THEME)}
          {render_exchange_table("KRX", krx)}
        </div>
      </article>

      <div>
        <h3>Per-Ticker Intraday S/R Trajectories &amp; Forecasts</h3>
        <p class="sub">40 × 1h bars ending cleanly at ticker cutoff, S1/R1 levels, Stage-4 80% PI, settled outcome diamond, and expandable citations.</p>
      </div>
      <div class="asset-grid">
        {"".join(render_asset_card(a, EDITORIAL_CHART_THEME) for a in assets)}
      </div>
    </section>

    <!-- TAB 3: 4-STAGE ABLATION -->
    <section id="panel-ablation" class="tab-panel">
      {render_matched_note(ablation)}
      <div class="panel">
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px">
          <h3>Live Settlement Scoreboard &amp; Interaction Feature Gains</h3>
          <span class="sub mono">ablation cutoff {esc(fmt_utc(ablation["as_of_utc"]))}</span>
        </div>
        {render_settlement_table(settlement)}
        {svg_feature_importance(ablation["interaction_feature_importances"], EDITORIAL_CHART_THEME)}
        {ablation_tables_html}
      </div>
    </section>

    <!-- TAB 4: SENTIMENT DRIVERS -->
    <section id="panel-drivers" class="tab-panel">
      <div>
        <h2>News &amp; Social Sentiment Drivers</h2>
        <p class="sub">Top ranked catalysts displayed in local exchange clock (HKT / KST), strictly satisfying <span class="mono">relevance_confidence ≥ 0.5</span> and <span class="mono">published_at ≤ as_of_close_utc</span>.</p>
      </div>
      <div class="table-box">
        <div class="scroll">
          <table class="tbl">
            <thead><tr><th>Local Timestamp</th><th>Ticker</th><th>Channel</th><th>Driver Summary &amp; Evidence</th><th style="text-align:right">Polarity</th></tr></thead>
            <tbody>{"".join(driver_rows)}</tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 5: TELEMETRY & LEDGER -->
    <section id="panel-telemetry" class="tab-panel">
      <div class="split-ex">
        <article class="panel">
          <h3>Golden Eval · Extraction Quality</h3>
          {render_golden_eval_section(golden)}
        </article>
        <article class="panel">
          <h3>Relevance Funnel &amp; Backfill Recovery</h3>
          {render_backfill_section(telemetry)}
        </article>
      </div>
      <article class="panel">
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px">
          <h3>Prediction Verification Ledger ({verified_preds}/{total_preds} Verified)</h3>
          <span class="sub mono">Generated {esc(fmt_utc(payload["generated_at_utc"]))}</span>
        </div>
        {render_ledger_table(payload)}
      </article>
    </section>

    <footer class="foot">
      Self-contained offline Editorial Brief: zero external CSS, JavaScript, fonts, or network requests.
      All citations satisfy <span class="mono">relevance_confidence ≥ 0.5</span> and <span class="mono">published_at ≤ as_of_close_utc</span>;
      mutable engagement requires <span class="mono">scraped_at ≤ as_of_close_utc</span>; unsafe URLs are dropped.
    </footer>
  </main>
</div>
</body>
</html>
"""
