"""Application settings loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    """Return the checkout that owns this package, or the CWD when installed.

    Anchoring ``.env`` and the default database path to the project root keeps
    them stable no matter which directory a script or test is launched from.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


PROJECT_ROOT = _find_project_root()


class Settings(BaseSettings):
    """Runtime configuration.

    Credentials are optional at construction time so that offline utilities
    (schema init, timestamp parsing, calendar math) work without secrets. Any
    component that actually calls an external service must use one of the
    ``require_*`` helpers, which fail loudly instead of silently degrading.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-3.5-flash-lite"
    db_path: Path = PROJECT_ROOT / "data" / "hengseng.duckdb"

    apify_token: SecretStr | None = None
    exa_api_key: SecretStr | None = None
    llm_api_key: SecretStr | None = None

    @field_validator("db_path", mode="after")
    @classmethod
    def _anchor_db_path(cls, value: Path) -> Path:
        """Resolve relative paths against the checkout, not the CWD.

        ``DB_PATH=data/custom.duckdb`` must point at the same file whether the
        caller launched pytest, a CLI, or a notebook from another directory.
        """
        if not value.is_absolute():
            return PROJECT_ROOT / value
        return value

    @staticmethod
    def _require(secret: SecretStr | None, env_name: str) -> str:
        if secret is None or not secret.get_secret_value().strip():
            raise ValueError(
                f"{env_name} is not configured. Set it in .env or the process "
                "environment; this agent does not fall back to mock credentials."
            )
        return secret.get_secret_value().strip()

    def require_apify_token(self) -> str:
        return self._require(self.apify_token, "APIFY_TOKEN")

    def require_exa_api_key(self) -> str:
        return self._require(self.exa_api_key, "EXA_API_KEY")

    def require_llm_api_key(self) -> str:
        return self._require(self.llm_api_key, "LLM_API_KEY")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
