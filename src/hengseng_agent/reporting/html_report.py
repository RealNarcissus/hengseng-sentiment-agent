"""Standalone, zero-script HTML report dispatcher for the Bento and Editorial themes.

Both themes share :mod:`hengseng_agent.reporting.html_common` and consume the
validated payload from :func:`hengseng_agent.reporting.data.build_report_payload`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import duckdb

from ..config import PROJECT_ROOT
from .bento import render_bento_report
from .data import (
    DEFAULT_GOLDEN_EVAL_PATH,
    ReportResult,
    build_report_payload,
)
from .editorial import render_editorial_report

ReportTheme = Literal["bento", "editorial"]

REPORT_THEMES: tuple[ReportTheme, ...] = ("bento", "editorial")
DEFAULT_REPORT_THEME: ReportTheme = "editorial"
DEFAULT_HTML_REPORT_PATH = PROJECT_ROOT / "data" / "hengseng_report.html"

_THEME_RENDERERS = {
    "bento": render_bento_report,
    "editorial": render_editorial_report,
}


def render_html_report(
    payload: dict[str, Any],
    *,
    theme: ReportTheme = DEFAULT_REPORT_THEME,
) -> str:
    """Render one standalone HTML document from a validated payload."""
    renderer = _THEME_RENDERERS.get(theme)
    if renderer is None:
        raise ValueError(
            f"Unsupported report theme {theme!r}; expected one of {REPORT_THEMES}."
        )
    return renderer(payload)


def generate_report(
    conn: duckdb.DuckDBPyConnection,
    *,
    ablation_report_path: Path | str,
    output_path: Path | str = DEFAULT_HTML_REPORT_PATH,
    model_version: str = "v1",
    golden_eval_path: Path | str | None = None,
    theme: ReportTheme = DEFAULT_REPORT_THEME,
) -> ReportResult:
    """Build the payload, write the chosen HTML report theme, and return counts."""
    payload = build_report_payload(
        conn,
        ablation_report_path=ablation_report_path,
        golden_eval_path=(
            golden_eval_path if golden_eval_path is not None else DEFAULT_GOLDEN_EVAL_PATH
        ),
        model_version=model_version,
    )
    document = render_html_report(payload, theme=theme)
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
    "DEFAULT_REPORT_THEME",
    "REPORT_THEMES",
    "ReportTheme",
    "generate_report",
    "render_html_report",
]
