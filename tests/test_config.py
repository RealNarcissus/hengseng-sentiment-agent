"""Settings: path anchoring and secret handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from hengseng_agent.config import PROJECT_ROOT, Settings


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (Path("data/custom.duckdb"), PROJECT_ROOT / "data" / "custom.duckdb"),
        ("data/custom.duckdb", PROJECT_ROOT / "data" / "custom.duckdb"),
        (Path("hengseng.duckdb"), PROJECT_ROOT / "hengseng.duckdb"),
    ],
    ids=["path", "str", "bare_filename"],
)
def test_relative_db_path_is_anchored_to_project_root(
    monkeypatch: pytest.MonkeyPatch, raw: Path | str, expected: Path
) -> None:
    monkeypatch.delenv("DB_PATH", raising=False)

    settings = Settings(db_path=raw)  # type: ignore[arg-type]

    assert settings.db_path == expected
    assert settings.db_path.is_absolute()


def test_absolute_db_path_is_preserved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("DB_PATH", raising=False)
    absolute = tmp_path / "explicit.duckdb"

    assert Settings(db_path=absolute).db_path == absolute


def test_default_db_path_lives_in_project_data_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DB_PATH", raising=False)

    assert Settings().db_path == PROJECT_ROOT / "data" / "hengseng.duckdb"


def test_default_llm_endpoint_targets_gemini_flash_lite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    settings = Settings(_env_file=None)

    assert (
        settings.llm_base_url
        == "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    assert settings.llm_model == "gemini-3.5-flash-lite"
