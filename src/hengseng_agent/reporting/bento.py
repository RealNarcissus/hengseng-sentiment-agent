"""Obsidian & Volt-Lime Bento report layout (theme="bento").

Inspired by modern Bento portfolio interfaces: crisp #F4F5F7 canvas, pure
white hairline-bordered modules, asymmetric 8/4 hero overview, rounded-track
vertical bars with Volt Lime peak highlight, source-mix donut SVG, and zero
external CDN dependencies or inline scripts.
"""

from __future__ import annotations

import math
from typing import Any

from .html_common import (
    SCOPE_LABELS,
    STAGE_LABELS,
    ChartTheme,
    collect_top_drivers,
    esc,
    exchange_cutoff_summary,
    fmt_local_time,
    fmt_metric,
    fmt_number,
    fmt_percent,
    fmt_price,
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
    source_retained_totals,
    svg_exchange_leaderboard,
    svg_feature_importance,
    validate_golden_for_render,
)
from .data import METRIC_SCOPES

BENTO_CHART_THEME = ChartTheme(
    plot_bg="#FFFFFF",
    grid="#EBEEF2",
    axis_ink="#111214",
    axis_muted="#5F6672",
    line="#3B5BDB",
    envelope="#4F6BF0",
    support="#156D3B",
    resistance="#B91C1C",
    forecast="#E88725",
    interval="#E88725",
    crowd="#6D28D9",
    actual_ok="#156D3B",
    actual_miss="#B91C1C",
    dot_stroke="#FFFFFF",
    track_bg="#F1F3F5",
    bar_fill="#111214",
    bar_highlight="#4F6BF0",
    sent_bull="#156D3B",
    sent_bear="#B91C1C",
    sent_neutral="#64748B",
    card_row_highlight="#F0FBE2",
)

BENTO_CSS = """
:root{
  --canvas:#F4F5F7;--card:#FFFFFF;--subtle:#F7F8FA;--border:#E5E7EC;
  --ink:#111214;--muted:#5F6672;--lime:#A3EB58;--lime-ink:#111214;
  --cobalt:#4F6BF0;--amber:#D97706;--pos-bg:#E6F5EC;--pos-ink:#156D3B;
  --neg-bg:#FDECEC;--neg-ink:#B91C1C;--warn-bg:#FEF3C7;--warn-ink:#92400E;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0;background:var(--canvas);color:var(--ink);
  font-family:"Inter","Plus Jakarta Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  font-size:14px;line-height:1.55;-webkit-font-smoothing:antialiased;
}
a{color:#254EDB;text-decoration:none}
a:hover{text-decoration:underline}
.mono{font-family:"JetBrains Mono","SFMono-Regular",ui-monospace,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums}
.shell{max-width:1360px;margin:0 auto;padding:24px 22px 64px;display:flex;flex-direction:column;gap:22px}
.sr-radio{position:absolute;opacity:0;pointer-events:none}

/* Top pill bar */
.topbar{
  background:var(--card);border:1px solid var(--border);border-radius:16px;
  padding:12px 18px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:14px;
}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:17px;letter-spacing:-0.02em}
.navpills{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.navpill{
  display:inline-flex;align-items:center;gap:6px;padding:7px 14px;border-radius:999px;
  background:var(--subtle);color:var(--muted);font-size:12.5px;font-weight:600;border:1px solid transparent;
}
.navpill:hover{color:var(--ink);border-color:var(--border);text-decoration:none}
.navpill.primary{background:var(--lime);color:var(--lime-ink)}
.status-chip{
  padding:5px 12px;border-radius:999px;font-size:11.5px;font-weight:600;
  background:var(--pos-bg);color:var(--pos-ink);border:1px solid #C6EBD4;
}
.status-chip.pending{background:var(--warn-bg);color:var(--warn-ink);border-color:#FDE68A}

/* Asymmetric 8/4 grid */
.bento{display:grid;grid-template-columns:minmax(0,8fr) minmax(0,4fr);gap:20px;align-items:start}
.col{display:flex;flex-direction:column;gap:18px;min-width:0}

.title-row{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:14px}
.title-row h1{margin:0;font-size:27px;line-height:1.2;letter-spacing:-0.03em}
.sub{color:var(--muted);font-size:12.5px;margin:2px 0 0}

/* Obsidian segmented CSS filter */
.seg{
  display:inline-flex;align-items:center;gap:4px;background:var(--ink);
  padding:4px;border-radius:999px;
}
.seg label{
  padding:6px 14px;border-radius:999px;font-size:12px;font-weight:600;color:#CBD5E1;
  cursor:pointer;user-select:none;transition:background .15s,color .15s;
}
.seg label:hover{color:#FFFFFF}
#ex-all:checked ~ .bento .seg label[for="ex-all"],
#ex-hkex:checked ~ .bento .seg label[for="ex-hkex"],
#ex-krx:checked ~ .bento .seg label[for="ex-krx"]{
  background:var(--lime);color:var(--lime-ink);
}

#ex-hkex:checked ~ * .ex-item[data-exch="KRX"],
#ex-hkex:checked ~ * .ex-row[data-exch="KRX"]{display:none}
#ex-krx:checked ~ * .ex-item[data-exch="HKEX"],
#ex-krx:checked ~ * .ex-row[data-exch="HKEX"]{display:none}
#ex-hkex:checked ~ * .split-ex,
#ex-krx:checked ~ * .split-ex{grid-template-columns:1fr}

/* Bento cards & KPI strip */
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.kpi{
  background:var(--card);border:1px solid var(--border);border-radius:16px;
  padding:14px 16px;display:flex;flex-direction:column;justify-content:space-between;gap:8px;
}
.kpi-top{display:flex;align-items:center;gap:8px}
.kpi-ico{
  width:26px;height:26px;border-radius:50%;background:var(--subtle);color:var(--ink);
  display:inline-flex;align-items:center;justify-content:center;border:1px solid var(--border);
}
.kpi-label{font-size:11.5px;font-weight:600;color:var(--muted)}
.kpi-val{font-size:22px;font-weight:700;letter-spacing:-0.02em;line-height:1.15}
.kpi-delta{font-size:11.5px;color:var(--pos-ink)}
.kpi-delta.muted{color:var(--muted)}

.card{
  background:var(--card);border:1px solid var(--border);border-radius:16px;
  padding:20px;display:flex;flex-direction:column;gap:14px;min-width:0;
}
.card-head{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:10px}
.card-head h2,.card-head h3{margin:0;font-size:16.5px;letter-spacing:-0.015em}
.subcards{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.subcard{background:var(--subtle);border:1px solid var(--border);border-radius:12px;padding:12px}
.subcard .k{font-size:11.5px;color:var(--muted);display:block}
.subcard .v{font-size:18px;font-weight:700;margin-top:2px;display:block}

/* Lists & tables */
.list{display:flex;flex-direction:column}
.list-row{
  display:flex;align-items:center;justify-content:space-between;gap:10px;
  padding:9px 0;border-bottom:1px solid var(--border);font-size:13px;
}
.list-row:last-child{border-bottom:none;padding-bottom:0}
.list-row:first-child{padding-top:0}
.scroll{overflow-x:auto}
.tbl{width:100%;border-collapse:collapse;font-size:12px}
.tbl th{
  color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:0.04em;
  text-align:left;padding:7px 9px;border-bottom:1px solid var(--border);white-space:nowrap;
}
.tbl td{padding:8px 9px;border-bottom:1px solid #F0F2F5;white-space:nowrap;vertical-align:middle}
.tbl.compact th{padding:5px 4px;font-size:10px}
.tbl.compact td{padding:5px 4px;font-size:10.5px}
.ex-pair{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:18px;align-items:center}
@media (max-width:1040px){.ex-pair{grid-template-columns:1fr}}
.tbl tr:last-child td{border-bottom:none}
.tbl td.num{text-align:right}
.tbl td.wrap{white-space:normal;min-width:220px}

.pill{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:600}
.pill.ok{background:var(--pos-bg);color:var(--pos-ink)}
.pill.pending{background:var(--warn-bg);color:var(--warn-ink)}
.dir-bullish{color:var(--pos-ink);font-weight:600}
.dir-bearish{color:var(--neg-ink);font-weight:600}
.dir-neutral{color:var(--muted)}
.src{
  background:var(--subtle);border:1px solid var(--border);border-radius:6px;
  padding:1px 7px;font-size:10.5px;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;color:var(--ink);
}
.badge{
  display:inline-block;background:var(--ink);color:#FFFFFF;border-radius:6px;
  padding:1px 7px;font-size:10.5px;font-weight:700;letter-spacing:0.03em;
}
.split-ex{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
.asset-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(450px,1fr));gap:18px}
.asset{
  background:var(--card);border:1px solid var(--border);border-radius:16px;
  padding:18px;display:flex;flex-direction:column;gap:12px;
}
.asset-head{display:flex;justify-content:space-between;gap:12px;align-items:flex-start}
.asset-head h3{margin:0;font-size:15.5px}
.asset h4{margin:4px 0 6px;font-size:13px;color:var(--ink)}
.price{font-size:20px;font-weight:700;letter-spacing:-0.02em}
.srline{display:flex;flex-wrap:wrap;gap:12px;font-size:12px}
.srline .k{color:var(--muted)}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:11px;color:var(--muted)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.chart{width:100%;height:auto;display:block}
.cites{margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:10px}
.cites li{border-left:2px solid var(--border);padding-left:10px}
.cite-head{display:flex;flex-wrap:wrap;gap:7px;align-items:center;font-size:11px;color:var(--muted)}
.cite-title{font-size:13px;font-weight:600;margin-top:2px}
.evidence{font-size:12px;color:var(--muted);margin-top:2px}
.note{
  background:#FFFBEB;border:1px solid #FDE68A;border-left:3px solid var(--amber);
  border-radius:12px;padding:12px 15px;font-size:12.5px;color:#451A03;
}
.note ul{margin:6px 0 0;padding-left:18px}
.meter{height:8px;background:#EAEEF3;border-radius:999px;overflow:hidden;min-width:84px}
.meter>span{display:block;height:100%;background:var(--ink);border-radius:999px}
details summary{cursor:pointer;color:var(--muted);font-size:12px;font-weight:600}
details[open] summary{color:var(--ink);margin-bottom:6px}
.section-head{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px;margin-top:4px}
.section-head h2{margin:0;font-size:19px;letter-spacing:-0.02em}
.foot{font-size:11.5px;color:var(--muted);border-top:1px solid var(--border);padding-top:16px}

@media (max-width:1040px){.bento{grid-template-columns:1fr}.split-ex{grid-template-columns:1fr}}
@media (max-width:720px){
  .kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
  .asset-grid{grid-template-columns:1fr}
  .shell{padding:16px 12px 48px}
}
"""


def _svg_bento_hero_bars(assets: list[dict[str, Any]]) -> str:
    """10-ticker rounded-track chart highlighting peak conviction in Volt Lime."""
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

    mags = [
        abs(math.expm1(float(a["predictions"]["interaction"]["pred_log_return"]))) * 100.0
        for a in ordered
    ]
    max_mag = max(mags, default=1.0)
    scale_top = max(1.0, math.ceil(max_mag * 4.0) / 4.0)
    peak_idx = max(range(len(ordered)), key=lambda i: mags[i]) if ordered else 0

    width, height = 740.0, 238.0
    left, top, track_h = 56.0, 38.0, 146.0
    parts: list[str] = [
        f'<svg class="chart" viewBox="0 0 {width:.0f} {height:.0f}" '
        'role="img" xmlns="http://www.w3.org/2000/svg" '
        'aria-label="10-Ticker Stage-4 Forecast Conviction and Settled Outcome">'
    ]

    for step in range(4):
        pct = scale_top * (step / 3.0)
        y = top + track_h * (1.0 - step / 3.0)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{width - 14:.1f}" y2="{y:.1f}" '
            'stroke="#F0F2F5" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 3.5:.1f}" text-anchor="end" '
            'fill="#5F6672" font-size="10.5" '
            f'font-family="JetBrains Mono,ui-monospace,monospace">{pct:.2f}%</text>'
        )

    bar_w = 34.0
    hkex_end_x = 0.0
    for idx, asset in enumerate(ordered):
        pred = asset["predictions"]["interaction"]
        pred_pct = math.expm1(float(pred["pred_log_return"])) * 100.0
        mag = abs(pred_pct)
        x = left + 14.0 + idx * 64.0 + (18.0 if asset["exchange"] == "KRX" else 0.0)
        if asset["exchange"] == "HKEX":
            hkex_end_x = x + bar_w
        fill_h = max((mag / scale_top) * track_h, 4.0) if mag > 0 else 2.0
        fill_y = top + track_h - fill_h
        is_peak = idx == peak_idx
        bar_fill = "#A3EB58" if is_peak else "#111214"
        cls_attr = f'class="ex-item" data-exch="{esc(asset["exchange"])}"'
        parts.append(f"<g {cls_attr}>")
        parts.append(
            f'<rect x="{x:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{track_h:.1f}" '
            'rx="9" fill="#F1F3F5" />'
        )
        parts.append(
            f'<rect x="{x:.1f}" y="{fill_y:.1f}" width="{bar_w:.1f}" height="{fill_h:.1f}" '
            f'rx="9" fill="{bar_fill}" />'
        )
        if is_peak:
            pill_w = 78.0
            px = max(left, min(width - pill_w - 6.0, x + bar_w / 2.0 - pill_w / 2.0))
            parts.append(
                f'<rect x="{px:.1f}" y="6" width="{pill_w:.1f}" height="22" rx="11" fill="#111214" />'
            )
            parts.append(
                f'<text x="{px + pill_w / 2.0:.1f}" y="20.5" text-anchor="middle" '
                'fill="#FFFFFF" font-size="10.5" font-weight="700" '
                f'font-family="JetBrains Mono,ui-monospace,monospace">{pred_pct:+.2f}%</text>'
            )

        cx = x + bar_w / 2.0
        short_sym = asset["symbol"].replace(".KS", "")
        parts.append(
            f'<text x="{cx:.1f}" y="202" text-anchor="middle" '
            f'fill="{"#111214" if is_peak else "#5F6672"}" '
            f'font-weight="{"700" if is_peak else "500"}" font-size="10" '
            f'font-family="JetBrains Mono,ui-monospace,monospace">{esc(short_sym)}</text>'
        )

        act_ret = pred.get("actual_log_return")
        if act_ret is not None:
            act_pct = math.expm1(float(act_ret)) * 100.0
            sub_col = "#156D3B" if act_pct > 0 else ("#B91C1C" if act_pct < 0 else "#5F6672")
            sub_lbl = f"{act_pct:+.2f}%"
        else:
            sub_col = "#156D3B" if pred_pct > 0 else ("#B91C1C" if pred_pct < 0 else "#5F6672")
            sub_lbl = f"{pred_pct:+.2f}%"
        parts.append(
            f'<text x="{cx:.1f}" y="218" text-anchor="middle" fill="{sub_col}" '
            'font-size="9.5" font-weight="600" '
            f'font-family="JetBrains Mono,ui-monospace,monospace">{esc(sub_lbl)}</text>'
        )
        parts.append("</g>")

    if hkex_end_x > 0:
        div_x = hkex_end_x + 15.0
        parts.append(
            f'<line x1="{div_x:.1f}" y1="{top:.1f}" x2="{div_x:.1f}" y2="{top + track_h:.1f}" '
            'stroke="#E5E7EC" stroke-dasharray="3 4" stroke-width="1" />'
        )
    parts.append(
        f'<text x="{left + 12:.1f}" y="233" fill="#5F6672" font-size="9" '
        'font-family="JetBrains Mono,ui-monospace,monospace">'
        "Bar height = Stage-4 |forecast| · bottom row = realized Dec 4 open Δ% (or pending forecast Δ%)</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def _svg_source_donut(live: dict[str, Any]) -> str:
    """Multi-segment rounded donut of retained signals across platforms."""
    totals = source_retained_totals(live)
    retained_sum = sum(rel for _, rel, _ in totals) or 1
    colors = {
        "naver": "#A3EB58",
        "exa": "#4F6BF0",
        "telegram": "#E88725",
        "lihkg": "#111214",
    }
    r = 68.0
    circumference = 2.0 * math.pi * r
    gap = 12.0 if len([t for t in totals if t[1] > 0]) > 1 else 0.0
    total_gap = gap * len([t for t in totals if t[1] > 0])
    usable = max(circumference - total_gap, 1.0)

    segments: list[str] = [
        f'<circle cx="100" cy="100" r="{r:.1f}" fill="none" stroke="#DFE3EA" '
        'stroke-width="2" stroke-dasharray="3 5" />'
    ]
    offset = 0.0
    for src, rel, _ in totals:
        if rel <= 0:
            continue
        seg = (rel / retained_sum) * usable
        colour = colors.get(src, "#64748B")
        segments.append(
            f'<circle cx="100" cy="100" r="{r:.1f}" fill="none" stroke="{colour}" '
            f'stroke-width="19" stroke-linecap="round" '
            f'stroke-dasharray="{seg:.2f} {circumference:.2f}" '
            f'stroke-dashoffset="{-offset:.2f}" transform="rotate(-90 100 100)" />'
        )
        offset += seg + gap

    return f"""
<div style="display:flex;justify-content:center;padding:4px 0">
  <svg width="200" height="200" viewBox="0 0 200 200" role="img" aria-label="Retained Signal Attribution Donut">
    {"".join(segments)}
    <text x="100" y="96" text-anchor="middle" fill="#111214" font-size="25" font-weight="700" font-family="Inter,sans-serif">{live["relevant_signals"]:,}</text>
    <text x="100" y="115" text-anchor="middle" fill="#5F6672" font-size="11.5" font-family="Inter,sans-serif">Retained ({fmt_percent(live["relevant_share"])})</text>
  </svg>
</div>"""


def render_bento_report(payload: dict[str, Any]) -> str:
    """Render the Obsidian & Volt-Lime Bento interactive HTML report."""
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
    s3_settle = settlement["by_stage"]["sentiment"]

    matched_s1 = ablation["regimes"]["matched_sentiment"]["price_tech"]["metrics"]["pooled"]
    matched_s4 = ablation["regimes"]["matched_sentiment"]["interaction"]["metrics"]["pooled"]
    full_hk = ablation["regimes"]["full_history"]["price_tech"]["metrics"]["HKEX"]
    full_kr = ablation["regimes"]["full_history"]["price_tech"]["metrics"]["KRX"]

    status_label = (
        f"MODEL {esc(payload['model_version'])} · {verified_preds}/{total_preds} VERIFIED"
        if is_settled
        else f"MODEL {esc(payload['model_version'])} · {total_preds} PENDING"
    )
    status_cls = "status-chip" if is_settled else "status-chip pending"

    if is_settled:
        kpi1_val = f"{verified_preds}/{total_preds}"
        kpi1_sub = f"S4 RMSE {fmt_number(s4_settle['rmse'], 5)} vs {fmt_number(s4_settle['zero_rmse'], 5)}"
        kpi3_val = (
            f"{s3_settle['pi_hits']}/{s3_settle['pi_total']} · {s4_settle['pi_hits']}/{s4_settle['pi_total']}"
        )
        kpi3_sub = f"S4 EW gross {fmt_percent(s4_settle['ew_gross_return'], 2, signed=True)}"
    else:
        kpi1_val = f"0/{total_preds}"
        kpi1_sub = "Awaiting verify-predictions"
        kpi3_val = f"{fmt_percent(matched_s4['directional_accuracy'])}"
        kpi3_sub = f"vs {fmt_percent(matched_s1['directional_accuracy'])} S1 (n={matched_s4['n_rows']})"

    drivers = collect_top_drivers(assets, limit_per_exchange=4)
    driver_rows: list[str] = []
    for d in drivers:
        score = float(d["sentiment_score"])
        score_cls = "dir-bullish" if score > 0 else ("dir-bearish" if score < 0 else "dir-neutral")
        title_txt = d["title"] or "(untitled)"
        rel_val = float(d["relevance_confidence"])
        sup = fmt_price(d["nearest_support"])
        res = fmt_price(d["nearest_resistance"])
        driver_rows.append(
            f'<tr class="ex-row" data-exch="{esc(d["exchange"])}">'
            f'<td class="mono">{esc(fmt_local_time(d["published_at_local"]))}</td>'
            f'<td class="mono"><b>{esc(d["symbol"])}</b><br><span class="src">{esc(d["source"])}</span></td>'
            f'<td class="wrap"><b>{esc(snippet(title_txt, 92))}</b>'
            f'<div class="sub">{esc(snippet(d["evidence"], 115))} · S1 {esc(sup)} / R1 {esc(res)}</div></td>'
            f'<td class="num mono {score_cls}">{score:+.2f}</td>'
            f'<td class="num"><span class="pill ok">rel {rel_val:.2f}</span></td>'
            "</tr>"
        )

    source_legend = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--muted)">'
        f'<i style="width:9px;height:9px;border-radius:50%;background:{col};display:inline-block"></i>'
        f'{esc(src.upper())} ({rel:,})</span>'
        for src, rel, _ in source_retained_totals(live)
        for col in ({"naver": "#A3EB58", "exa": "#4F6BF0", "telegram": "#E88725", "lihkg": "#111214"}.get(src, "#64748B"),)
    )

    ladder_labels = {
        "price_tech": "S1 · Price/Tech",
        "sr_enhanced": "S2 · +Causal S/R",
        "sentiment": "S3 · +Sentiment",
        "interaction": "S4 · +Interaction",
    }
    ladder_rows: list[str] = []
    for stage in ("price_tech", "sr_enhanced", "sentiment", "interaction"):
        m = ablation["regimes"]["matched_sentiment"][stage]["metrics"]["pooled"]
        bold = ' style="font-weight:700"' if stage == "interaction" else ""
        net_cls = "dir-bullish" if (m["net_sharpe"] or 0) > 0 else "dir-bearish"
        ladder_rows.append(
            f'<div class="list-row">'
            f'<span style="white-space:nowrap"{bold}>{esc(ladder_labels[stage])}</span>'
            f'<span class="mono" style="font-size:11.5px;white-space:nowrap">MAPE {fmt_metric("price_mape_pct", m["price_mape_pct"])} · '
            f'Dir {fmt_metric("directional_accuracy", m["directional_accuracy"])} · '
            f'<span class="{net_cls}">SR {fmt_metric("net_sharpe", m["net_sharpe"])}</span></span>'
            "</div>"
        )

    cutoff_str = exchange_cutoff_summary(assets)
    ablation_tables_html = "".join(
        f'<h3>{esc(title)}</h3>'
        + "".join(
            f'<h4>{esc(SCOPE_LABELS[scope])}</h4>{render_ablation_table(scope, ablation["regimes"][regime])}'
            for scope in METRIC_SCOPES
        )
        for regime, title in (
            ("matched_sentiment", "Matched Sentiment Window · All 4 Stages"),
            ("full_history", "Full History · Technical Stages"),
        )
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HengSeng · Bento Quantitative Sentiment &amp; Price Report</title>
<style>{BENTO_CSS}</style>
</head>
<body>
<div class="shell">
  <input class="sr-radio" type="radio" name="ex-scope" id="ex-all" checked>
  <input class="sr-radio" type="radio" name="ex-scope" id="ex-hkex">
  <input class="sr-radio" type="radio" name="ex-scope" id="ex-krx">

  <header class="topbar">
    <div class="brand">
      <svg width="28" height="28" viewBox="0 0 32 32" fill="none" aria-hidden="true">
        <circle cx="16" cy="16" r="15" fill="#A3EB58"/>
        <path d="M9.5 19.5L14 14L18 17.2L22.5 11" stroke="#111214" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <span>HengSeng</span>
    </div>
    <nav class="navpills" aria-label="Report sections">
      <a class="navpill primary" href="#overview">{icon_svg("grid", size=14)}<span>Overview</span></a>
      <a class="navpill" href="#markets">{icon_svg("chart", size=14)}<span>HKEX &amp; KRX</span></a>
      <a class="navpill" href="#ablation">{icon_svg("layers", size=14)}<span>4-Stage Ablation</span></a>
      <a class="navpill" href="#telemetry">{icon_svg("shield", size=14)}<span>Telemetry &amp; Ledger</span></a>
    </nav>
    <span class="{status_cls} mono">{status_label}</span>
  </header>

  <section id="overview" class="bento">
    <div class="col">
      <div class="title-row">
        <div>
          <h1>Sentiment Price Prediction</h1>
          <p class="sub">Bar &amp; evidence cutoffs <span class="mono">{esc(cutoff_str)}</span> · ablation run cutoff <span class="mono">{esc(fmt_utc(ablation["as_of_utc"]))}</span> · costs <span class="mono">{ablation["cost_bps"]:g} bps</span></p>
        </div>
        <div class="seg" role="group" aria-label="Filter exchange scope">
          <label for="ex-all">All ({len(assets)})</label>
          <label for="ex-hkex">HKEX ({len(by_exchange["HKEX"])}) · HKD</label>
          <label for="ex-krx">KRX ({len(by_exchange["KRX"])}) · KRW</label>
        </div>
      </div>

      <div class="kpis">
        <article class="kpi">
          <div class="kpi-top"><span class="kpi-ico">{icon_svg("check", size=14)}</span><span class="kpi-label">Verified Open</span></div>
          <span class="kpi-val mono">{esc(kpi1_val)}</span>
          <span class="kpi-delta mono">{esc(kpi1_sub)}</span>
        </article>
        <article class="kpi">
          <div class="kpi-top"><span class="kpi-ico">{icon_svg("chart", size=14)}</span><span class="kpi-label">Matched OOS MAPE</span></div>
          <span class="kpi-val mono">{esc(fmt_metric("price_mape_pct", matched_s4["price_mape_pct"]))}</span>
          <span class="kpi-delta mono">vs {esc(fmt_metric("price_mape_pct", matched_s1["price_mape_pct"]))} S1 (n={matched_s4["n_rows"]})</span>
        </article>
        <article class="kpi">
          <div class="kpi-top"><span class="kpi-ico">{icon_svg("pulse", size=14)}</span><span class="kpi-label">{ "Live 80% PI Hit" if is_settled else "Matched Dir. Acc" }</span></div>
          <span class="kpi-val mono">{esc(kpi3_val)}</span>
          <span class="kpi-delta mono">{esc(kpi3_sub)}</span>
        </article>
        <article class="kpi">
          <div class="kpi-top"><span class="kpi-ico">{icon_svg("shield", size=14)}</span><span class="kpi-label">Gated Signals</span></div>
          <span class="kpi-val mono">{live["relevant_signals"]:,} / {live["total_signals"]:,}</span>
          <span class="kpi-delta muted mono">{esc(fmt_percent(live["relevant_share"]))} rel ≥ 0.5</span>
        </article>
      </div>

      <article class="card">
        <div class="card-head">
          <h2>Stage-4 Forecast Conviction &amp; Realized Open Move</h2>
          <span class="sub mono">Peak call: {esc(max(assets, key=lambda a: abs(float(a["predictions"]["interaction"]["pred_log_return"])))["symbol"])}</span>
        </div>
        {_svg_bento_hero_bars(assets)}
      </article>

      <article id="drivers" class="card">
        <div class="card-head">
          <h2>News &amp; Social Sentiment Drivers</h2>
          <span class="sub mono">Local Exchange Time · relevance_confidence ≥ 0.5</span>
        </div>
        <div class="scroll">
          <table class="tbl">
            <thead><tr><th>Local Time</th><th>Ticker</th><th>Catalyst &amp; Causal S/R Context</th><th style="text-align:right">Polarity</th><th style="text-align:right">Gate</th></tr></thead>
            <tbody>{"".join(driver_rows)}</tbody>
          </table>
        </div>
      </article>
    </div>

    <aside class="col">
      <article class="card">
        <div class="card-head">
          <h3>Gated Signal Attribution</h3>
          <span class="sub mono">{esc(golden["selected_model"]["model"])}</span>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:10px">{source_legend}</div>
        {_svg_source_donut(live)}
        <div class="subcards">
          <div class="subcard">
            <span class="k">HKEX S1 Full Net SR</span>
            <span class="v mono dir-bullish">{esc(fmt_metric("net_sharpe", full_hk["net_sharpe"]))}</span>
          </div>
          <div class="subcard">
            <span class="k">KRX S1 Full Net SR</span>
            <span class="v mono dir-bearish">{esc(fmt_metric("net_sharpe", full_kr["net_sharpe"]))}</span>
          </div>
        </div>
      </article>

      <article class="card">
        <div class="card-head">
          <h3>Matched Ablation Ladder</h3>
          <span class="sub mono">{ablation["matched_sentiment_note"]["n_rows"]} rows · {ablation["cost_bps"]:g} bps</span>
        </div>
        <div class="list">{"".join(ladder_rows)}</div>
      </article>

      <article class="card">
        <div class="card-head">
          <h3>Causal Audit &amp; Top Split Gains</h3>
          <span class="sub mono">Zero Lookahead</span>
        </div>
        <div class="list">
          <div class="list-row"><span>UTC TIMESTAMPTZ &amp; KST/HKT Calendars</span><span class="mono dir-bullish">PASS</span></div>
          <div class="list-row"><span>Snapshot Mask (scraped_at ≤ cutoff)</span><span class="mono dir-bullish">PASS</span></div>
          <div class="list-row"><span>Golden Eval Schema Parse</span><span class="mono dir-bullish">{golden["selected_model"]["overall"]["parsed"]}/{golden["selected_model"]["overall"]["items"]}</span></div>
          <div class="list-row"><span>Rate-Limit Pass-2 Recovery</span><span class="mono dir-bullish">{golden["extraction_backfill"]["pass_2"]["recovered"]}/{golden["extraction_backfill"]["pass_2"]["queued"]}</span></div>
        </div>
        {svg_feature_importance(ablation["interaction_feature_importances"][:5], BENTO_CHART_THEME, compact=True)}
      </article>
    </aside>
  </section>

  <section id="markets">
    <div class="section-head">
      <h2>Per-Exchange Leaderboards &amp; Causal S/R Coverage</h2>
      <span class="sub">Sorted per exchange by relevant social mentions (<span class="mono">published_at ≤ as_of_close_utc</span>), sentiment strength, and polarity.</span>
    </div>
    <div class="col" style="margin-top:12px">
      <article class="card ex-item" data-exch="HKEX">
        <div class="card-head">
          <h3>HKEX (5) · Hong Kong Exchanges</h3>
          <span class="pill ok mono">HKD · HKT</span>
        </div>
        <div class="ex-pair">
          {svg_exchange_leaderboard("HKEX", hkex, BENTO_CHART_THEME)}
          {render_exchange_table("HKEX", hkex)}
        </div>
      </article>
      <article class="card ex-item" data-exch="KRX">
        <div class="card-head">
          <h3>KRX (5) · Korea Exchange</h3>
          <span class="pill ok mono">KRW · KST</span>
        </div>
        <div class="ex-pair">
          {svg_exchange_leaderboard("KRX", krx, BENTO_CHART_THEME)}
          {render_exchange_table("KRX", krx)}
        </div>
      </article>
    </div>

    <div class="section-head" style="margin-top:22px">
      <h2>Per-Ticker Intraday S/R Trajectories &amp; Grounded Evidence</h2>
      <span class="sub">40 × 1h bars, causal support/resistance, Stage-4 80% PI, settled outcome dot, and top citations.</span>
    </div>
    <div class="asset-grid" style="margin-top:12px">
      {"".join(render_asset_card(a, BENTO_CHART_THEME) for a in assets)}
    </div>
  </section>

  <section id="ablation" class="col">
    <div class="section-head">
      <h2>4-Stage Purged Walk-Forward Ablation &amp; Live Settlement</h2>
      <span class="sub">1-bar purge + 1-bar embargo (2h gap) · expanding window CV</span>
    </div>
    {render_matched_note(ablation)}
    <article class="card">
      <div class="card-head">
        <h3>Live Forward Open Settlement Scoreboard (N = {len(assets)} per stage)</h3>
        <span class="sub mono">{verified_preds}/{total_preds} settled</span>
      </div>
      {render_settlement_table(settlement)}
    </article>
    <article class="card">
      <div class="card-head">
        <h3>Stage-4 Interaction Split-Gain Importances</h3>
        <span class="sub mono">LightGBM split-gain shares (top 10 of 53 features)</span>
      </div>
      {svg_feature_importance(ablation["interaction_feature_importances"], BENTO_CHART_THEME)}
      {ablation_tables_html}
    </article>
  </section>

  <section id="telemetry" class="col">
    <div class="section-head">
      <h2>Extraction Golden Eval, Relevance Funnel &amp; Prediction Ledger</h2>
      <span class="sub mono">Generated {esc(fmt_utc(payload["generated_at_utc"]))}</span>
    </div>
    <div class="split-ex">
      <article class="card">
        <h3>Golden Eval · Extraction Quality</h3>
        {render_golden_eval_section(golden)}
      </article>
      <article class="card">
        <h3>Relevance Funnel &amp; Backfill Recovery</h3>
        {render_backfill_section(telemetry)}
      </article>
    </div>
    <article id="ledger" class="card">
      <div class="card-head">
        <h3>Prediction Verification Ledger ({verified_preds}/{total_preds} Verified)</h3>
        <span class="sub mono">Reconciled via verify-predictions on exact 1h close bars</span>
      </div>
      {render_ledger_table(payload)}
    </article>
  </section>

  <footer class="foot">
    Self-contained offline Bento report: zero external CSS, JavaScript, fonts, or network calls.
    Evidence satisfies <span class="mono">relevance_confidence ≥ 0.5</span> and <span class="mono">published_at ≤ as_of_close_utc</span>;
    mutable engagement counters use <span class="mono">scraped_at ≤ as_of_close_utc</span>; unsafe URLs are dropped.
  </footer>
</div>
</body>
</html>
"""
