"""Offline tests for the Slice 5 reporting payload and HTML renderer."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import time as time_module
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from hengseng_agent import cli
from hengseng_agent.config import get_settings
from hengseng_agent.modeling.features import FEATURE_STAGES
from hengseng_agent.reporting import (
    DEFAULT_HTML_REPORT_PATH,
    DEFAULT_REPORT_THEME,
    REPORT_THEMES,
    build_report_payload,
    generate_report,
    render_html_report,
)
from hengseng_agent.reporting.data import (
    DEFAULT_GOLDEN_EVAL_PATH,
    METRIC_KEYS,
    METRIC_SCOPES,
    _safe_url,
)
from hengseng_agent.reporting.editorial import EDITORIAL_CHART_THEME
from hengseng_agent.storage.db import init_db
from hengseng_agent.storage.writers import upsert_rows
from hengseng_agent.universe import ASSETS

UTC = timezone.utc
AS_OF = datetime(2026, 12, 3, 8, 0, tzinfo=UTC)
BASE_PRICES: dict[str, float] = {
    "0700.HK": 340.0,
    "9988.HK": 150.0,
    "3690.HK": 120.0,
    "1810.HK": 45.0,
    "0981.HK": 30.0,
    "005930.KS": 72_000.0,
    "000660.KS": 180_000.0,
    "035420.KS": 210_000.0,
    "005380.KS": 240_000.0,
    "373220.KS": 410_000.0,
}


def _hourly_close(symbol: str, index: int) -> float:
    base = BASE_PRICES[symbol]
    return base + base * 0.01 * math.sin(index / 4.0) + base * 0.0002 * index


def _daily_close(symbol: str, index: int) -> float:
    base = BASE_PRICES[symbol]
    return base + base * 0.008 * math.sin(index / 3.0)


def _insert_bars(conn, asset, as_of: datetime = AS_OF) -> None:
    ingested_at = as_of
    hourly: list[dict[str, object]] = []
    for index in range(60):
        start = as_of - timedelta(hours=60 - index)
        close = _hourly_close(asset.symbol, index)
        hourly.append(
            {
                "bar_start_utc": start,
                "bar_end_utc": start + timedelta(hours=1),
                "open": close,
                "high": close * 1.003,
                "low": close * 0.997,
                "close": close,
                "volume": 1_000,
            }
        )
    daily: list[dict[str, object]] = []
    for index in range(20):
        start = as_of - timedelta(days=20 - index)
        close = _daily_close(asset.symbol, index)
        daily.append(
            {
                "bar_start_utc": start,
                "bar_end_utc": start + timedelta(days=1),
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 100_000,
            }
        )
    for interval_minutes, bars in ((60, hourly), (1440, daily)):
        upsert_rows(
            conn,
            "ohlcv_bars",
            [
                {
                    "symbol": asset.symbol,
                    "exchange": asset.exchange.value,
                    "interval_minutes": interval_minutes,
                    "source": "test",
                    "ingested_at": ingested_at,
                    **bar,
                }
                for bar in bars
            ],
        )


def _insert_ledger(
    conn,
    asset,
    *,
    as_of: datetime = AS_OF,
    verified_stage: str | None = None,
) -> None:
    current = _hourly_close(asset.symbol, 59)
    rows: list[dict[str, object]] = []
    for index, stage in enumerate(FEATURE_STAGES):
        predicted = current * math.exp(0.001 * (index + 1))
        actual = current * math.exp(0.004) if stage == verified_stage else None
        rows.append(
            {
                "prediction_id": f"pred_{asset.local_code}_{stage}",
                "symbol": asset.symbol,
                "exchange": asset.exchange.value,
                "model_stage": stage,
                "model_version": "v1",
                "as_of_close_utc": as_of,
                "target_bar_open_utc": as_of,
                "target_bar_close_utc": as_of + timedelta(hours=1),
                "current_price": current,
                "pred_log_return": 0.001 * (index + 1),
                "pred_price_next": predicted,
                "pred_lower": current * 0.98,
                "pred_upper": current * 1.02,
                "position_side": "long" if index % 2 == 0 else "short",
                "position_size": 0.2 + index * 0.05,
                "actual_price_next": actual,
                "actual_log_return": math.log(0.004 + 1.0) if actual else None,
                "verified_at": as_of + timedelta(hours=1) if actual else None,
                "created_at": as_of - timedelta(hours=1),
            }
        )
    upsert_rows(conn, "prediction_ledger", rows)


def _insert_post(
    conn,
    asset,
    *,
    post_id: str,
    title: str,
    evidence: str = "evidence text",
    url: str | None = None,
    published_at: datetime,
    relevance: float = 0.9,
    conviction: float = 0.8,
    sentiment_score: float = 0.4,
    direction: str = "bullish",
    is_sarcastic: bool = False,
    crowd_price_level: float | None = None,
    source: str = "lihkg",
    scraped_at: datetime | None = None,
    likes: int | None = None,
    views: int | None = None,
    author_followers: int | None = None,
) -> None:
    upsert_rows(
        conn,
        "raw_posts",
        [
            {
                "source": source,
                "post_id": post_id,
                "exchange": asset.exchange.value,
                "symbol": asset.symbol,
                "title": title,
                "text": evidence,
                "author": "tester",
                "author_followers": author_followers,
                "url": url,
                "published_at": published_at,
                "scraped_at": scraped_at if scraped_at is not None else published_at + timedelta(minutes=1),
                "likes": likes,
                "views": views,
                "language": "en",
            }
        ],
    )
    upsert_rows(
        conn,
        "extracted_signals",
        [
            {
                "signal_id": f"sig_{post_id}",
                "source": source,
                "source_item_id": post_id,
                "symbol": asset.symbol,
                "exchange": asset.exchange.value,
                "sentiment_score": sentiment_score,
                "direction": direction,
                "conviction": conviction,
                "relevance_confidence": relevance,
                "crowd_price_level": crowd_price_level,
                "is_sarcastic": is_sarcastic,
                "catalyst_type": "earnings",
                "evidence": evidence,
                "prompt_version": "v1",
                "model": "test-model",
                "prompt_tokens": 12,
                "completion_tokens": 4,
                "published_at": published_at,
                "extracted_at": published_at + timedelta(minutes=2),
            }
        ],
    )


def _insert_news(
    conn,
    asset,
    *,
    article_id: str,
    title: str,
    url: str,
    published_at: datetime,
    evidence: str = "news evidence",
    relevance: float = 0.85,
) -> None:
    upsert_rows(
        conn,
        "news_articles",
        [
            {
                "article_id": article_id,
                "symbol": asset.symbol,
                "exchange": asset.exchange.value,
                "title": title,
                "url": url,
                "source_name": "Test Wire",
                "author": "reporter",
                "summary": "summary",
                "text": evidence,
                "published_at": published_at,
                "ingested_at": published_at + timedelta(minutes=1),
                "exa_score": 0.9,
                "search_query": "test",
            }
        ],
    )
    upsert_rows(
        conn,
        "extracted_signals",
        [
            {
                "signal_id": f"sig_{article_id}",
                "source": "exa",
                "source_item_id": article_id,
                "symbol": asset.symbol,
                "exchange": asset.exchange.value,
                "sentiment_score": -0.2,
                "direction": "bearish",
                "conviction": 0.6,
                "relevance_confidence": relevance,
                "crowd_price_level": None,
                "is_sarcastic": False,
                "catalyst_type": "news",
                "evidence": evidence,
                "prompt_version": "v1",
                "model": "test-model",
                "prompt_tokens": 20,
                "completion_tokens": 6,
                "published_at": published_at,
                "extracted_at": published_at + timedelta(minutes=2),
            }
        ],
    )


def _scope_metrics(n_rows: int, shift: float = 0.0) -> dict[str, float | None]:
    return {
        "n_rows": n_rows,
        "n_timestamps": 53 if n_rows < 1000 else 364,
        "annualization_factor": 51.68 + shift,
        "rmse": 0.0142 + shift,
        "mae": 0.0091,
        "zero_baseline_rmse": 0.0132,
        "zero_baseline_mae": 0.0088,
        "price_mape_pct": 1.05 + shift,
        "zero_baseline_mape_pct": 0.99,
        "directional_accuracy": 0.45 + shift,
        "spearman_ic": -0.13 + shift,
        "spearman_pvalue": 0.02,
        "gross_sharpe": -9.7 + shift,
        "net_sharpe": -15.1 + shift,
        "hit_rate": 0.41 + shift,
        "max_drawdown": -0.109 + shift,
        "avg_turnover": 0.56 + shift,
        "total_gross_return": -0.07,
        "total_net_return": -0.098 + shift,
    }


def _write_ablation(path: Path, as_of: datetime = AS_OF) -> Path:
    def evaluation(stage: str, n_rows: int) -> dict[str, object]:
        return {
            "stage": stage,
            "features": ["ret_1h", "vol_24h", "sent_4h"],
            "training_rows": 575,
            "evaluated_rows": n_rows,
            "evaluated_timestamps": 53 if n_rows < 1000 else 364,
            "skipped_folds": 0,
            "folds": [],
            "residual_sigma": 0.014,
            "metrics": {
                scope: _scope_metrics(n_rows, shift=index * 0.001)
                for index, scope in enumerate(METRIC_SCOPES)
            },
            "feature_importances": {
                "ret_1h": 0.41,
                "vol_24h": 0.22,
                "sent_4h": 0.14,
                "sr_dist_pct": 0.09,
            },
        }

    document = {
        "as_of_utc": as_of.isoformat(),
        "sentiment_window_start_utc": (as_of - timedelta(days=10)).isoformat(),
        "model_version": "v1",
        "cost_bps": 12.0,
        "regimes": {
            "full_history": {
                "price_tech": evaluation("price_tech", 1975),
                "sr_enhanced": evaluation("sr_enhanced", 1975),
            },
            "matched_sentiment": {
                stage: evaluation(stage, 290) for stage in FEATURE_STAGES
            },
        },
        "ledger": {"rows_written": 40, "forecasts": []},
    }
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


@pytest.fixture()
def env(tmp_path: Path):
    """A complete synthetic database plus a matching ablation report."""
    conn = init_db(tmp_path / "report.duckdb")
    for asset in ASSETS:
        _insert_bars(conn, asset)
        _insert_ledger(
            conn,
            asset,
            verified_stage="interaction" if asset.symbol == "0700.HK" else None,
        )
    ablation_path = _write_ablation(tmp_path / "ablation.json")
    try:
        yield conn, ablation_path
    finally:
        conn.close()


def _payload(conn, path: Path, **kwargs) -> dict:
    kwargs.setdefault("generated_at_utc", AS_OF + timedelta(hours=2))
    return build_report_payload(conn, ablation_report_path=path, **kwargs)


def _asset(payload: dict, symbol: str) -> dict:
    return next(item for item in payload["assets"] if item["symbol"] == symbol)


def test_citations_are_relevance_gated_and_strictly_causal(env) -> None:
    conn, ablation_path = env
    asset = next(item for item in ASSETS if item.symbol == "0700.HK")
    _insert_post(
        conn,
        asset,
        post_id="future",
        title="FUTURE_LEAK_MARKER",
        published_at=AS_OF + timedelta(seconds=1),
        relevance=1.0,
    )
    _insert_post(
        conn,
        asset,
        post_id="low",
        title="LOW_RELEVANCE_MARKER",
        published_at=AS_OF - timedelta(hours=1),
        relevance=0.49,
    )
    _insert_post(
        conn,
        asset,
        post_id="valid",
        title="VALID_CITATION_MARKER",
        published_at=AS_OF - timedelta(hours=2),
        relevance=0.9,
    )

    payload = _payload(conn, ablation_path)
    html = render_html_report(payload)
    serialized = json.dumps(payload)

    assert "VALID_CITATION_MARKER" in serialized
    assert "VALID_CITATION_MARKER" in html
    for marker in ("FUTURE_LEAK_MARKER", "LOW_RELEVANCE_MARKER"):
        assert marker not in serialized
        assert marker not in html

    citations = _asset(payload, "0700.HK")["citations"]
    assert [item["title"] for item in citations] == ["VALID_CITATION_MARKER"]
    assert citations[0]["relevance_confidence"] >= 0.5


def test_html_escapes_untrusted_text_and_drops_unsafe_urls(env) -> None:
    conn, ablation_path = env
    hkex = next(item for item in ASSETS if item.symbol == "0700.HK")
    krx = next(item for item in ASSETS if item.symbol == "005930.KS")
    _insert_post(
        conn,
        hkex,
        post_id="xss",
        title="<script>alert(1)</script>",
        evidence="</script><img src=x onerror=alert(2)>",
        url="javascript:alert(1)",
        published_at=AS_OF - timedelta(hours=1),
    )
    _insert_news(
        conn,
        krx,
        article_id="news-xss",
        title='Quotes " & <b>bold</b>',
        url="https://example.com/a?x=1&y=2",
        published_at=AS_OF - timedelta(hours=2),
    )

    payload = _payload(conn, ablation_path)
    for theme in REPORT_THEMES:
        html = render_html_report(payload, theme=theme)
        assert "<script" not in html
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
        assert "</script><img" not in html
        assert "<img" not in html
        assert "&lt;img src=x onerror=alert(2)&gt;" in html
        assert 'href="javascript:' not in html
        assert "javascript:alert(1)" not in html
        assert 'href="https://example.com/a?x=1&amp;y=2"' in html
        assert 'rel="noopener noreferrer"' in html
        assert "&lt;b&gt;bold&lt;/b&gt;" in html

    hkex_citation = _asset(payload, "0700.HK")["citations"][0]
    assert hkex_citation["url"] is None
    krx_citation = _asset(payload, "005930.KS")["citations"][0]
    assert krx_citation["url"] == "https://example.com/a?x=1&y=2"


def test_missing_ablation_report_fails_explicitly(env, tmp_path: Path) -> None:
    conn, _ = env
    with pytest.raises(FileNotFoundError, match="Ablation report"):
        build_report_payload(conn, ablation_report_path=tmp_path / "missing.json")


def test_malformed_ablation_report_fails_explicitly(env, tmp_path: Path) -> None:
    conn, _ = env
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"as_of_utc": AS_OF.isoformat()}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing key"):
        build_report_payload(conn, ablation_report_path=broken)


def test_missing_golden_eval_fails_explicitly(env, tmp_path: Path) -> None:
    conn, ablation_path = env
    with pytest.raises(FileNotFoundError, match="Golden eval baseline"):
        build_report_payload(
            conn,
            ablation_report_path=ablation_path,
            golden_eval_path=tmp_path / "missing-golden.json",
        )


def test_empty_prediction_ledger_is_not_replaced_with_fake_numbers(env) -> None:
    conn, ablation_path = env
    conn.execute("DELETE FROM prediction_ledger")
    with pytest.raises(ValueError, match="no rows for model_version 'v1'"):
        build_report_payload(conn, ablation_report_path=ablation_path)


def test_unrequested_model_version_fails_explicitly(env) -> None:
    conn, ablation_path = env
    with pytest.raises(ValueError, match="no rows for model_version 'v9'"):
        build_report_payload(
            conn, ablation_report_path=ablation_path, model_version="v9"
        )


def test_ablation_model_version_must_match_the_ledger(env, tmp_path: Path) -> None:
    conn, ablation_path = env
    document = json.loads(ablation_path.read_text(encoding="utf-8"))
    document["model_version"] = "v0"
    mismatched = tmp_path / "mismatched.json"
    mismatched.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="model_version 'v0'"):
        build_report_payload(conn, ablation_report_path=mismatched)


def test_incomplete_ticker_stages_fail_explicitly(env) -> None:
    conn, ablation_path = env
    conn.execute(
        "DELETE FROM prediction_ledger WHERE symbol = '0700.HK' AND model_stage = 'sentiment'"
    )
    with pytest.raises(ValueError, match="missing stage"):
        build_report_payload(conn, ablation_report_path=ablation_path)


def test_end_to_end_report_and_cli(
    env,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    conn, ablation_path = env
    asset = next(item for item in ASSETS if item.symbol == "0700.HK")
    _insert_post(
        conn,
        asset,
        post_id="valid",
        title="Valid citation",
        url="https://example.com/post",
        published_at=AS_OF - timedelta(hours=3),
    )

    output = tmp_path / "report.html"
    result = generate_report(
        conn,
        ablation_report_path=ablation_path,
        output_path=output,
    )
    assert result.path == output
    assert result.assets == 10
    assert result.predictions == 40
    assert result.verified == 1
    assert result.citations == 1

    html = output.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html
    assert "Quantitative Sentiment Brief" in html
    assert "HKEX (5)" in html and "KRX (5)" in html
    assert "4-Stage Ablation" in html
    assert "Telemetry &amp; Ledger" in html
    assert "Verified Open" in html and "Matched OOS MAPE" in html and "Gated Signals" in html
    assert "#D97706" in html and "#6D28D9" in html and "#0284C7" in html
    assert html.count('<svg class="chart"') == 15
    assert "Price MAPE" in html
    assert "<script" not in html
    assert "gemini-3.5-flash-lite" in html
    assert "gemini-3-flash-preview" in html
    assert "gemini-3.8-flash" in html
    assert "907" in html and "1,217" in html
    assert "relevance_confidence ≥ 0.5" in html
    assert "12 bps" in html
    assert "Verified" in html
    assert ">Pending</span>" in html
    assert result.payload["settlement"]["verified_predictions"] == 1
    assert result.payload["settlement"]["total_predictions"] == 40
    assert ".tab-panel{display:none" in html
    for tab_id in ("v-overview", "v-markets", "v-ablation", "v-drivers", "v-telemetry", "ex-all", "ex-hkex", "ex-krx"):
        assert f'id="{tab_id}"' in html
    assert html.count('<details class="cite-fold"') == 10

    verified_asset = _asset(result.payload, "0700.HK")
    assert verified_asset["predictions"]["interaction"]["actual_price_next"] is not None
    assert verified_asset["predictions"]["interaction"]["verified_at"] is not None
    other = _asset(result.payload, "9988.HK")
    assert other["predictions"]["interaction"]["actual_price_next"] is None

    # Bento alternate theme also renders cleanly and shares payload invariants.
    bento_output = tmp_path / "bento.html"
    bento_result = generate_report(
        conn,
        ablation_report_path=ablation_path,
        output_path=bento_output,
        theme="bento",
    )
    bento_html = bento_output.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in bento_html
    assert "<script" not in bento_html
    assert bento_html.count('<svg class="chart"') == 15
    assert "Stage-4 Forecast Conviction" in bento_html
    assert "4-Stage Ablation" in bento_html
    assert ".tab-panel{display:none" in bento_html
    for tab_id in ("v-overview", "v-markets", "v-ablation", "v-drivers", "v-telemetry", "ex-all", "ex-hkex", "ex-krx"):
        assert f'id="{tab_id}"' in bento_html
    assert bento_html.count('<details class="cite-fold"') == 10
    assert bento_result.verified == 1

    with pytest.raises(ValueError, match="Unsupported report theme"):
        render_html_report(result.payload, theme="unknown")  # type: ignore[arg-type]

    # CLI round trip against the same database.
    monkeypatch.setenv("DB_PATH", str(tmp_path / "report.duckdb"))
    get_settings.cache_clear()
    try:
        code = cli.main(
            [
                "render-report",
                "--ablation-report",
                str(ablation_path),
                "--output",
                str(tmp_path / "cli-report.html"),
                "--model-version",
                "v1",
                "--theme",
                "editorial",
            ]
        )
    finally:
        get_settings.cache_clear()

    captured = capsys.readouterr().out
    assert code == 0
    assert "[report] path=" in captured
    assert "assets=10" in captured
    assert "predictions=40" in captured
    assert "verified=1" in captured
    assert "citations=1" in captured
    assert (tmp_path / "cli-report.html").is_file()
    assert DEFAULT_HTML_REPORT_PATH.name == "hengseng_report.html"


def test_default_golden_baseline_is_the_committed_artifact() -> None:
    assert DEFAULT_REPORT_THEME == "editorial"
    assert len(
        {
            EDITORIAL_CHART_THEME.line,
            EDITORIAL_CHART_THEME.envelope,
            EDITORIAL_CHART_THEME.support,
            EDITORIAL_CHART_THEME.resistance,
            EDITORIAL_CHART_THEME.interval,
            EDITORIAL_CHART_THEME.crowd,
            EDITORIAL_CHART_THEME.actual_ok,
            EDITORIAL_CHART_THEME.actual_miss,
        }
    ) == 8
    assert EDITORIAL_CHART_THEME.forecast == EDITORIAL_CHART_THEME.interval
    assert DEFAULT_GOLDEN_EVAL_PATH.is_file()
    document = json.loads(DEFAULT_GOLDEN_EVAL_PATH.read_text(encoding="utf-8"))
    assert document["selected_model"]["model"] == "gemini-3.5-flash-lite"
    assert document["dataset"]["items"] == 36


def test_report_is_invariant_under_the_host_timezone(env) -> None:
    if not hasattr(time_module, "tzset"):
        pytest.skip("time.tzset is unavailable on this platform")
    conn, ablation_path = env
    baseline = _payload(conn, ablation_path)
    baseline_html = {theme: render_html_report(baseline, theme=theme) for theme in REPORT_THEMES}

    original = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "Asia/Seoul"
        time_module.tzset()
        shifted = _payload(conn, ablation_path)
        shifted_html = {theme: render_html_report(shifted, theme=theme) for theme in REPORT_THEMES}
    finally:
        if original is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = original
        time_module.tzset()

    assert json.dumps(baseline, sort_keys=True) == json.dumps(shifted, sort_keys=True)
    assert baseline_html == shifted_html
    assert _asset(baseline, "0700.HK")["as_of_close_utc"].endswith("+00:00")


def test_payload_is_json_serializable_and_keeps_required_metrics(env) -> None:
    conn, ablation_path = env
    payload = _payload(conn, ablation_path)
    json.dumps(payload)
    ablation = payload["ablation"]
    for regime, stages in ablation["regimes"].items():
        for stage, evaluation in stages.items():
            for scope in METRIC_SCOPES:
                for key in METRIC_KEYS:
                    assert key in evaluation["metrics"][scope]
    assert ablation["matched_sentiment_note"]["n_rows"] == 290
    assert ablation["matched_sentiment_note"]["approx_trading_days"] == 5
    assert ablation["matched_sentiment_note"]["cost_bps"] == 12.0
    assert len(ablation["interaction_feature_importances"]) == 4


def test_news_join_enforces_source_and_prompt_version(env) -> None:
    conn, ablation_path = env
    asset = next(item for item in ASSETS if item.symbol == "0700.HK")
    published = AS_OF - timedelta(hours=2)

    # Insert an Exa article ONLY in news_articles whose id collides with a
    # separate LIHKG raw_post: without `e.source = 'exa'`, the LIHKG signal
    # would wrongly join news_articles and steal its title/URL.
    upsert_rows(
        conn,
        "news_articles",
        [
            {
                "article_id": "shared-id",
                "symbol": asset.symbol,
                "exchange": asset.exchange.value,
                "title": "Wrong Colliding Exa Title",
                "url": "https://wrong.example/exa",
                "source_name": "Wrong Wire",
                "author": "reporter",
                "summary": "summary",
                "text": "news text",
                "published_at": published,
                "ingested_at": published + timedelta(minutes=1),
                "exa_score": 0.9,
                "search_query": "test",
            }
        ],
    )
    _insert_post(
        conn,
        asset,
        post_id="shared-id",
        title="True LIHKG Post Title",
        url="https://lihkg.example/post",
        published_at=published - timedelta(minutes=10),
        source="lihkg",
    )
    _insert_news(
        conn,
        asset,
        article_id="exa-only",
        title="True Exa News Title",
        url="https://news.example/exa",
        published_at=published,
    )
    # A second prompt_version ('v2') for the same item must not duplicate rows.
    upsert_rows(
        conn,
        "extracted_signals",
        [
            {
                "signal_id": "sig_exa_v2",
                "source": "exa",
                "source_item_id": "exa-only",
                "symbol": asset.symbol,
                "exchange": asset.exchange.value,
                "sentiment_score": 0.9,
                "direction": "bullish",
                "conviction": 1.0,
                "relevance_confidence": 1.0,
                "crowd_price_level": None,
                "is_sarcastic": False,
                "catalyst_type": "earnings",
                "evidence": "second prompt version",
                "prompt_version": "v2",
                "model": "test-model",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "published_at": published,
                "extracted_at": published + timedelta(minutes=1),
            }
        ],
    )

    payload = _payload(conn, ablation_path)
    citations = _asset(payload, "0700.HK")["citations"]
    assert len(citations) == 2
    by_source = {c["source"]: c for c in citations}
    assert by_source["lihkg"]["title"] == "True LIHKG Post Title"
    assert by_source["exa"]["title"] == "True Exa News Title"
    assert all(c["evidence"] != "second prompt version" for c in citations)


def test_safe_url_and_renderer_defense_in_depth(env) -> None:
    assert _safe_url("HTTP://example.com/a") == "HTTP://example.com/a"
    assert _safe_url("  https://example.com/path?q=1  ") == "https://example.com/path?q=1"
    for bad in (
        None,
        "",
        "javascript:alert(1)",
        "\tjavascript:alert(1)",
        "java\nscript:alert(1)",
        "vbscript:msgbox(1)",
        "data:text/html,<script>alert(1)</script>",
        "//evil.example.com/x",
        "https://a.com/\nfoo",
        "https://a.com/\tbar",
    ):
        assert _safe_url(bad) is None

    conn, ablation_path = env
    payload = _payload(conn, ablation_path)
    mutated = copy.deepcopy(payload)
    mutated["assets"][0]["citations"] = [
        {
            "signal_id": "s1",
            "source": "lihkg",
            "direction": "bullish",
            "sentiment_score": 0.5,
            "conviction": 0.8,
            "relevance_confidence": 0.9,
            "is_sarcastic": False,
            "crowd_price_level": None,
            "evidence": "test",
            "published_at_utc": AS_OF.isoformat(),
            "published_at_local": "2026-12-03 16:00 HKT",
            "title": "Injected href",
            "url": "javascript:alert(6)",
            "origin": "tester",
            "rank_score": 1.0,
        }
    ]
    rendered = render_html_report(mutated)
    assert "javascript:alert(6)" not in rendered
    assert "Injected href" in rendered


def test_missing_nested_golden_fields_fail_explicitly(env, tmp_path: Path) -> None:
    conn, ablation_path = env
    template = json.loads(DEFAULT_GOLDEN_EVAL_PATH.read_text(encoding="utf-8"))

    for key_path, expected_match in (
        (("extraction_backfill", "pass_1", "queued"), "queued"),
        (("extraction_backfill", "counting_unit"), "counting_unit"),
        (("relevance_gate", "retained_share"), "retained_share"),
        (("captured_on",), "captured_on"),
    ):
        tampered = copy.deepcopy(template)
        node = tampered
        for key in key_path[:-1]:
            node = node[key]
        del node[key_path[-1]]
        bad_path = tmp_path / f"bad_{'_'.join(key_path)}.json"
        bad_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match=expected_match):
            _payload(conn, ablation_path, golden_eval_path=bad_path)

    payload = _payload(conn, ablation_path)
    for key_path, expected_match in (
        (("selected_model", "model"), "model"),
        (("selected_model", "dev", "direction_accuracy"), "direction_accuracy"),
        (("model_comparison", 0, "model"), "model"),
        (("model_comparison", 0, "status"), "status"),
        (("relevance_gate", "retained_share"), "retained_share"),
        (("extraction_backfill", "counting_unit"), "counting_unit"),
        (("captured_on",), "captured_on"),
    ):
        mutated = copy.deepcopy(payload)
        node = mutated["telemetry"]["golden_eval"]
        for key in key_path[:-1]:
            node = node[key]
        del node[key_path[-1]]
        with pytest.raises(ValueError, match=expected_match):
            render_html_report(mutated)


def test_header_distinguishes_exchange_cutoffs_and_svg_edge_cases(env) -> None:
    conn, ablation_path = env
    payload = _payload(conn, ablation_path)
    mutated = copy.deepcopy(payload)
    first = mutated["assets"][0]
    first["bars"] = [
        {**bar, "high": 340.0, "low": 340.0, "close": 340.0}
        for bar in first["bars"]
    ]
    first["support_resistance"]["nearest_support"] = None
    first["support_resistance"]["nearest_resistance"] = None
    first["predictions"]["interaction"]["pred_lower"] = None
    first["predictions"]["interaction"]["pred_upper"] = None
    first["predictions"]["interaction"]["pred_price_next"] = 900.0
    # Make ablation cutoff strictly distinct from ticker cutoffs to test labeling.
    mutated["ablation"]["as_of_utc"] = (AS_OF + timedelta(hours=6)).isoformat()

    rendered_bento = render_html_report(mutated, theme="bento")
    assert "Bar &amp; evidence cutoffs" in rendered_bento
    assert "ablation run cutoff" in rendered_bento
    assert "Causal as-of cutoff" not in rendered_bento
    rendered_editorial = render_html_report(mutated, theme="editorial")
    assert "ablation cutoff" in rendered_editorial

    for rendered in (rendered_bento, rendered_editorial):
        match = re.search(r'<circle cx="[^"]+" cy="([^"]+)" r="4\.2"', rendered)
        assert match is not None
        cy = float(match.group(1))
        assert 0.0 <= cy <= 290.0


def test_per_exchange_sorting_by_mentions_sentiment_and_causal_engagement(env) -> None:
    conn, ablation_path = env
    hk_top = next(item for item in ASSETS if item.symbol == "9988.HK")
    hk_mid = next(item for item in ASSETS if item.symbol == "1810.HK")
    kr_top = next(item for item in ASSETS if item.symbol == "373220.KS")

    for index in range(3):
        _insert_post(
            conn,
            hk_top,
            post_id=f"hk-top-{index}",
            title=f"BABA mention {index}",
            published_at=AS_OF - timedelta(hours=4 - index),
            sentiment_score=0.5,
            direction="bullish",
            likes=10,
            views=100,
            author_followers=5000,
        )
    # Post-cutoff scraped engagement on 1810.HK must be masked out causally,
    # even though the post's sentiment counts (published_at <= AS_OF).
    _insert_post(
        conn,
        hk_mid,
        post_id="hk-mid-0",
        title="Xiaomi bearish post scraped after close",
        published_at=AS_OF - timedelta(hours=2),
        scraped_at=AS_OF + timedelta(minutes=15),
        sentiment_score=-0.7,
        direction="bearish",
        likes=9999,
        views=88888,
        author_followers=777777,
    )
    _insert_post(
        conn,
        kr_top,
        post_id="kr-top-0",
        title="LGES bullish post",
        published_at=AS_OF - timedelta(hours=1),
        sentiment_score=0.6,
        direction="bullish",
        source="naver",
        likes=42,
        views=320,
    )

    payload = _payload(conn, ablation_path)
    assert payload["universe"]["by_exchange"]["HKEX"][:2] == ["9988.HK", "1810.HK"]
    assert payload["universe"]["by_exchange"]["KRX"][0] == "373220.KS"

    baba = _asset(payload, "9988.HK")
    assert baba["exchange_rank"] == 1
    assert baba["social_summary"]["relevant_social_signals"] == 3
    assert baba["social_summary"]["sentiment_direction"] == "bullish"
    assert baba["social_summary"]["causal_likes"] == 30
    assert baba["social_summary"]["causal_views"] == 300
    assert baba["social_summary"]["max_author_followers"] == 5000

    xiaomi = _asset(payload, "1810.HK")
    assert xiaomi["exchange_rank"] == 2
    assert xiaomi["social_summary"]["relevant_social_signals"] == 1
    assert xiaomi["social_summary"]["sentiment_direction"] == "bearish"
    assert xiaomi["social_summary"]["causal_engagement_posts"] == 0
    assert xiaomi["social_summary"]["causal_likes"] == 0
    assert xiaomi["social_summary"]["causal_views"] == 0
    assert xiaomi["social_summary"]["max_author_followers"] is None

    tencent = _asset(payload, "0700.HK")
    assert tencent["social_summary"]["weighted_sentiment_score"] is None
    assert tencent["social_summary"]["sentiment_direction"] == "neutral"

    rendered = render_html_report(payload)
    assert rendered.index("#1 9988.HK") < rendered.index("#2 1810.HK")
    assert "9,999" not in rendered
    assert "88,888" not in rendered
    assert "0/1 scraped≤cutoff" in rendered
    assert "3/3 scraped≤cutoff" in rendered
    assert "published_at ≤ as_of_close_utc" in rendered
    assert "scraped_at ≤ as_of_close_utc" in rendered


def test_per_exchange_sort_tie_breaks(env) -> None:
    conn, ablation_path = env
    assets_by_sym = {item.symbol: item for item in ASSETS}
    specs = [
        ("0700.HK", 0.8, "bullish"),
        ("1810.HK", -0.8, "bearish"),
        ("9988.HK", 0.3, "bullish"),
        ("3690.HK", 0.1, "bullish"),
        ("0981.HK", 0.1, "bullish"),
    ]
    for sym, score, direction in specs:
        for idx in range(2):
            _insert_post(
                conn,
                assets_by_sym[sym],
                post_id=f"tie-{sym}-{idx}",
                title=f"{sym} post {idx}",
                published_at=AS_OF - timedelta(hours=idx + 1),
                sentiment_score=score,
                direction=direction,
            )

    payload = _payload(conn, ablation_path)
    assert payload["universe"]["by_exchange"]["HKEX"] == [
        "0700.HK",
        "1810.HK",
        "9988.HK",
        "0981.HK",
        "3690.HK",
    ]
