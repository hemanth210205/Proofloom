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


def test_llm_defaults() -> None:
    s = make(env="test")
    assert s.llm.base_url == "http://127.0.0.1:11434"
    assert s.llm.temperature == 0.2
    assert s.llm.max_output_tokens == 1024
    assert s.llm.max_retries == 2
    assert s.llm.keep_alive == "5m"
    assert s.llm.seed is None


@pytest.mark.parametrize(
    ("var", "value", "match"),
    [
        ("PL_LLM__MAX_RETRIES", "3", "less than or equal to 2"),
        ("PL_LLM__TEMPERATURE", "2.5", "less than or equal to 2"),
        ("PL_LLM__MAX_OUTPUT_TOKENS", "4096", "must be < num_ctx"),
        ("PL_LLM__MIN_OUTPUT_TOKENS", "2000", "min_output_tokens must be <="),
        ("PL_LLM__MIN_ATTEMPT_SECONDS", "999", "min_attempt_seconds must be <="),
        ("PL_LLM__KEEP_ALIVE", "five minutes", "String should match pattern"),
    ],
)
def test_llm_invalid_values_rejected(
    monkeypatch: pytest.MonkeyPatch, var: str, value: str, match: str
) -> None:
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError, match=match):
        make(env="test")


@pytest.mark.parametrize("value", ["0", "-1m", "30s", "5m", "1h", "1.5h", "1h30m", "500ms"])
def test_keep_alive_accepts_ollama_durations(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("PL_LLM__KEEP_ALIVE", value)
    assert make(env="test").llm.keep_alive == value


# Ollama v0.40.14 parses string keep_alive with Go's time.ParseDuration, which rejects every
# unit-less value except "0": these would fail EVERY chat request with HTTP 400.
@pytest.mark.parametrize("value", ["-1", "10", "1.5", "", "5 m", "5min"])
def test_keep_alive_rejects_values_ollama_cannot_parse(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("PL_LLM__KEEP_ALIVE", value)
    with pytest.raises(ValidationError, match="String should match pattern"):
        make(env="test")


def test_db_url_is_secret_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PL_DB__URL", "postgresql+psycopg://u:hunter2@localhost/db")
    s = make(env="test")
    assert "hunter2" not in repr(s)


# ---------------------------------------------------------------- Phase 3 settings groups

def test_research_settings_defaults() -> None:
    s = make(env="test")
    assert (s.search.provider, s.search.max_results, s.search.safesearch) == (
        "ddgs", 10, "moderate")
    assert s.fetch.allowed_ports == [80, 443]
    assert (s.fetch.max_bytes, s.fetch.max_redirects, s.fetch.concurrency) == (2_000_000, 3, 2)
    assert s.fetch.respect_robots is True
    assert (s.evidence.chunk_chars, s.evidence.chunk_overlap) == (800, 150)
    assert s.evidence.min_relative_score is None  # unvalidated threshold stays disabled
    assert s.limits.max_active_jobs_per_user == 3


@pytest.mark.parametrize(
    ("var", "value", "match"),
    [
        ("PL_SEARCH__PROVIDER", "google", "Input should be 'ddgs' or 'searxng'"),
        ("PL_SEARCH__MAX_RESULTS", "0", "greater than or equal to 1"),
        ("PL_SEARCH__SAFESEARCH", "strict", "Input should be"),
        ("PL_FETCH__MAX_BYTES", "1000", "greater than or equal to 65536"),
        ("PL_FETCH__MAX_BYTES", "20000000", "less than or equal to 10000000"),
        ("PL_FETCH__CONCURRENCY", "8", "less than or equal to 4"),
        ("PL_FETCH__MAX_TEXT_CHARS", "600000", "less than or equal to 500000"),
        ("PL_FETCH__ALLOWED_PORTS", "[]", "at least 1 item"),
        ("PL_FETCH__ALLOWED_PORTS", "[443, 70000]", "between 1 and 65535"),
        ("PL_FETCH__READ_TIMEOUT_SECONDS", "30", "total_timeout_seconds must be >="),
        ("PL_EVIDENCE__CHUNK_OVERLAP", "800", "chunk_overlap must be < chunk_chars"),
        ("PL_EVIDENCE__MIN_RELATIVE_SCORE", "1.5", "less than or equal to 1"),
        ("PL_LIMITS__MAX_ACTIVE_JOBS_PER_USER", "0", "greater than or equal to 1"),
        ("PL_LIMITS__MAX_TASK_SECONDS", "10", "greater than or equal to 30"),
    ],
)
def test_research_settings_rejected(
    monkeypatch: pytest.MonkeyPatch, var: str, value: str, match: str
) -> None:
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError, match=match):
        make(env="test")


def test_searxng_requires_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PL_SEARCH__PROVIDER", "searxng")
    with pytest.raises(ValidationError, match="searxng_url must be set"):
        make(env="test")
    monkeypatch.setenv("PL_SEARCH__SEARXNG_URL", "http://127.0.0.1:8888")
    assert make(env="test").search.provider == "searxng"


def test_agent_defaults() -> None:
    from proofloom.core.config import effective_lease_seconds

    s = make(env="test")
    a = s.agents
    assert (a.min_questions, a.max_questions, a.max_question_chars) == (2, 5, 300)
    assert a.refine_queries is False                       # off for Qwen3 1.7B
    assert (a.critic_approve_score, a.critic_min_coverage, a.critic_max_attempts) == (70, 0.5, 2)
    assert a.lease_seconds is None
    assert effective_lease_seconds(a, s.llm) == s.llm.total_timeout_seconds + 60


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"PL_AGENTS__MIN_QUESTIONS": "6"}, "min_questions must be <= max_questions"),
        ({"PL_AGENTS__WRITER_MAX_OUTPUT_TOKENS": "4040"}, "must be < num_ctx - margin"),
        ({"PL_AGENTS__CRITIC_MAX_OUTPUT_TOKENS": "100"}, "must be >= min_output_tokens"),
        ({"PL_AGENTS__LEASE_SECONDS": "120"}, "lease_seconds must be >="),
        ({"PL_LLM__TOTAL_TIMEOUT_SECONDS": "600", "PL_AGENTS__LEASE_SECONDS": "600"},
         "lease_seconds must be >="),
        ({"PL_AGENTS__MAX_QUESTION_CHARS": "500"}, "max_question_chars must be <="),
        ({"PL_AGENTS__CRITIC_MIN_COVERAGE": "1.5"}, "less than or equal to 1"),
        ({"PL_AGENTS__CRITIC_MAX_ATTEMPTS": "0"}, "greater than or equal to 1"),
    ],
)
def test_agent_settings_rejected(monkeypatch: pytest.MonkeyPatch, env: dict[str, str],
                                 match: str) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValidationError, match=match):
        make(env="test")


def test_lease_follows_the_llm_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    from proofloom.core.config import effective_lease_seconds

    monkeypatch.setenv("PL_LLM__TOTAL_TIMEOUT_SECONDS", "600")
    s = make(env="test")
    assert effective_lease_seconds(s.agents, s.llm) == 660
    monkeypatch.setenv("PL_AGENTS__LEASE_SECONDS", "900")
    assert make(env="test").agents.lease_seconds == 900


def test_search_stage4_defaults() -> None:
    s = make(env="test").search
    assert (s.ddgs_backend, s.searxng_language, s.max_query_chars) == ("duckduckgo", None, 400)
    assert (s.max_response_bytes, s.retry_backoff_seconds, s.region) == (2_000_000, 1.0, "wt-wt")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("http://127.0.0.1:8888", "http://127.0.0.1:8888"),
        ("  http://127.0.0.1:8888/  ", "http://127.0.0.1:8888"),
        ("https://search.example.org/searx/", "https://search.example.org/searx"),
        ("HTTP://Search.Example.org", "http://search.example.org"),
    ],
)
def test_searxng_url_normalised(monkeypatch: pytest.MonkeyPatch, value: str,
                                expected: str) -> None:
    monkeypatch.setenv("PL_SEARCH__SEARXNG_URL", value)
    assert make(env="test").search.searxng_url == expected


@pytest.mark.parametrize(
    ("var", "value", "match"),
    [
        ("PL_SEARCH__SEARXNG_URL", "ftp://127.0.0.1", "http\\(s\\) URL"),
        ("PL_SEARCH__SEARXNG_URL", "127.0.0.1:8888", "http\\(s\\) URL"),
        ("PL_SEARCH__SEARXNG_URL", "http://u:p@127.0.0.1:8888", "credentials"),
        ("PL_SEARCH__SEARXNG_URL", "http://127.0.0.1:8888/?format=html", "query or fragment"),
        ("PL_SEARCH__SEARXNG_URL", "http://127.0.0.1:8888/#x", "query or fragment"),
        ("PL_SEARCH__SEARXNG_URL", "http://[::1", "not a valid URL"),
        ("PL_SEARCH__DDGS_BACKEND", "auto", "not 'auto'"),
        ("PL_SEARCH__DDGS_BACKEND", "Bing", "should match pattern"),
        ("PL_SEARCH__DDGS_BACKEND", "bing,brave", "should match pattern"),
        ("PL_SEARCH__REGION", "US", "should match pattern"),
        ("PL_SEARCH__SEARXNG_LANGUAGE", "english", "should match pattern"),
        ("PL_SEARCH__MAX_QUERY_CHARS", "0", "greater than or equal to 1"),
        ("PL_SEARCH__MAX_RESPONSE_BYTES", "1000", "greater than or equal to 65536"),
        ("PL_SEARCH__MAX_RETRIES", "3", "less than or equal to 2"),
        ("PL_SEARCH__TIMEOUT_SECONDS", "0", "greater than 0"),
        ("PL_SEARCH__RETRY_BACKOFF_SECONDS", "-1", "greater than or equal to 0"),
    ],
)
def test_search_settings_rejected(
    monkeypatch: pytest.MonkeyPatch, var: str, value: str, match: str
) -> None:
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError, match=match):
        make(env="test")


def test_text_cap_matches_database_ceiling() -> None:
    # FetchSettings.max_text_chars must never allow more than the DB CHECK accepts.
    from proofloom.core.config import FetchSettings
    from proofloom.database.models.evidence import SOURCE_TEXT_MAX_CHARS

    assert FetchSettings.model_fields["max_text_chars"].metadata[-1].le == SOURCE_TEXT_MAX_CHARS
