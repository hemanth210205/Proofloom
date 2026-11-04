"""Centralised, typed application settings.

Every tunable — database, auth, model names, search provider, workflow limits — lives here so
agents and services never hardcode them. Values come from environment variables prefixed with
``PL_`` (nested groups use ``__``, e.g. ``PL_LLM__CHAT_MODEL``) or from the repo-root ``.env``.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]

_MIN_SECRET_LENGTH = 32


class Environment(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


class DatabaseSettings(BaseModel):
    url: SecretStr = SecretStr(
        "postgresql+psycopg://proofloom:proofloom@127.0.0.1:5433/proofloom"
    )
    pool_size: int = Field(default=5, ge=1, le=50)
    max_overflow: int = Field(default=2, ge=0, le=50)
    pool_timeout_seconds: int = Field(default=10, ge=1)
    echo: bool = False

    @field_validator("url")
    @classmethod
    def _require_psycopg_driver(cls, v: SecretStr) -> SecretStr:
        # One driver for SQLAlchemy and the LangGraph checkpointer (psycopg 3).
        if not v.get_secret_value().startswith("postgresql+psycopg://"):
            raise ValueError("database URL must use the 'postgresql+psycopg://' driver")
        return v


class AuthSettings(BaseModel):
    jwt_secret: SecretStr | None = None
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = Field(default=60, ge=1, le=24 * 60)


class LLMSettings(BaseModel):
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    chat_model: str = "qwen3:1.7b"
    embedding_model: str = "nomic-embed-text:v1.5"
    num_ctx: int = Field(default=4096, ge=512)
    timeout_seconds: float = Field(default=120.0, gt=0)
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-TinyBERT-L2-v2"


class SearchSettings(BaseModel):
    provider: str = "ddgs"
    searxng_url: str = ""


class LimitSettings(BaseModel):
    max_concurrent_jobs: int = Field(default=1, ge=1)
    max_concurrent_llm_calls: int = Field(default=1, ge=1)
    max_revision_iterations: int = Field(default=2, ge=0, le=10)
    max_sources_per_task: int = Field(default=5, ge=1, le=50)
    max_job_seconds: int = Field(default=3600, ge=60)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PL_",
        env_nested_delimiter="__",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Environment = Environment.DEVELOPMENT
    log_level: str = "INFO"
    log_json: bool = True
    cors_origins: list[str] = ["http://localhost:5173"]

    db: DatabaseSettings = DatabaseSettings()
    auth: AuthSettings = AuthSettings()
    llm: LLMSettings = LLMSettings()
    search: SearchSettings = SearchSettings()
    limits: LimitSettings = LimitSettings()

    @model_validator(mode="after")
    def _validate_secret(self) -> Settings:
        secret = self.auth.jwt_secret
        if secret is None or not secret.get_secret_value():
            if self.env is Environment.TEST:
                return self
            raise ValueError(
                "PL_AUTH__JWT_SECRET must be set (outside the test environment). "
                'Generate one with: python -c "import secrets; print(secrets.token_urlsafe(48))"'
            )
        if len(secret.get_secret_value()) < _MIN_SECRET_LENGTH:
            raise ValueError(f"PL_AUTH__JWT_SECRET must be at least {_MIN_SECRET_LENGTH} chars")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
