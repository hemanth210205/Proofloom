import pytest
from pydantic import ValidationError

from proofloom.core.config import Environment, Settings


def make(**env: str) -> Settings:
    return Settings(_env_file=None, **env)  # type: ignore[arg-type]


def test_defaults_match_hardware_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PL_AUTH__JWT_SECRET", raising=False)
    s = make(env="test")
    assert s.limits.max_concurrent_jobs == 1
    assert s.limits.max_concurrent_llm_calls == 1
    assert s.limits.max_revision_iterations == 2
    assert s.llm.num_ctx == 4096
    assert s.llm.chat_model == "qwen3:1.7b"
    assert s.llm.reranker_enabled is False


def test_secret_required_outside_test(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PL_AUTH__JWT_SECRET", raising=False)
    with pytest.raises(ValidationError, match="JWT_SECRET must be set"):
        make(env="development")


def test_short_secret_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PL_AUTH__JWT_SECRET", "short")
    with pytest.raises(ValidationError, match="at least 32"):
        make(env="production")


def test_nested_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PL_LLM__CHAT_MODEL", "qwen3:4b")
    monkeypatch.setenv("PL_LIMITS__MAX_REVISION_ITERATIONS", "3")
    s = make(env="test")
    assert s.env is Environment.TEST
    assert s.llm.chat_model == "qwen3:4b"
    assert s.limits.max_revision_iterations == 3


def test_non_psycopg_driver_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PL_DB__URL", "postgresql+asyncpg://u:p@localhost/db")
    with pytest.raises(ValidationError, match="psycopg"):
        make(env="test")


def test_db_url_is_secret_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PL_DB__URL", "postgresql+psycopg://u:hunter2@localhost/db")
    s = make(env="test")
    assert "hunter2" not in repr(s)
