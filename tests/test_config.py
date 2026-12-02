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
