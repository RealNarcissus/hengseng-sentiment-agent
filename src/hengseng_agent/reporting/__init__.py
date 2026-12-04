"""Slice 5 reporting: pure payload assembly plus a standalone HTML renderer."""

from .data import (
    DEFAULT_GOLDEN_EVAL_PATH,
    MAX_CITATIONS_PER_ASSET,
    TRAJECTORY_BARS,
    ReportResult,
    build_report_payload,
)
from .html_report import (
    DEFAULT_HTML_REPORT_PATH,
    DEFAULT_REPORT_THEME,
    REPORT_THEMES,
    ReportTheme,
    generate_report,
    render_html_report,
)

__all__ = [
    "DEFAULT_GOLDEN_EVAL_PATH",
    "DEFAULT_HTML_REPORT_PATH",
    "DEFAULT_REPORT_THEME",
    "MAX_CITATIONS_PER_ASSET",
    "REPORT_THEMES",
    "ReportTheme",
    "TRAJECTORY_BARS",
    "ReportResult",
    "build_report_payload",
    "generate_report",
    "render_html_report",
]
