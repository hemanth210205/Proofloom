"""Centralised, typed application settings.

Every tunable — database, auth, model names, search provider, workflow limits — lives here so
agents and services never hardcode them. Values come from environment variables prefixed with
``PL_`` (nested groups use ``__``, e.g. ``PL_LLM__CHAT_MODEL``) or from the repo-root ``.env``.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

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
    google_client_id: str | None = None

    @field_validator("google_client_id")
    @classmethod
    def _clean_google_client_id(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v or None


# Ollama parses a string keep_alive with Go's time.ParseDuration (api/types.go
# Duration.UnmarshalJSON, v0.40.14), which rejects unit-less values other than "0": "10" and
# "-1" fail every request with HTTP 400. So a unit is required ("5m", "1h30m", "-1m" = forever).
_KEEP_ALIVE_PATTERN = r"^(0|-?(\d+(\.\d+)?(ns|us|µs|ms|s|m|h))+)$"


class LLMSettings(BaseModel):
    provider: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    api_key: SecretStr | None = None
    chat_model: str = "qwen3:1.7b"
    embedding_model: str = "nomic-embed-text:v1.5"
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-TinyBERT-L2-v2"

    # --- Generation ---
    num_ctx: int = Field(default=4096, ge=512, description="Model context window (tokens).")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(
        default=1024, ge=16, description="Default output cap per call (Ollama num_predict)."
    )
    min_output_tokens: int = Field(
        default=128, ge=16,
        description="Smallest output cap worth attempting; below this a call is not made.",
    )
    context_safety_margin_tokens: int = Field(default=64, ge=0)
    seed: int | None = Field(default=None, description="Fixed seed for reproducible eval runs.")
    keep_alive: str = Field(
        default="5m", pattern=_KEEP_ALIVE_PATTERN,
        description="How long Ollama keeps the model loaded after a call: a Go duration with a "
        "unit ('5m', '1h30m'), '0' to unload at once, or a negative duration ('-1m') to keep it "
        "loaded indefinitely.",
    )

    # --- Retries and time limits ---
    max_retries: int = Field(
        default=2, ge=0, le=2,
        description="Retries for invalid/truncated structured output only (never for "
        "timeouts or connection failures).",
    )
    connect_timeout_seconds: float = Field(default=5.0, gt=0)
    timeout_seconds: float = Field(
        default=120.0, gt=0, description="Per-attempt read timeout (includes model load)."
    )
    total_timeout_seconds: float = Field(
        default=300.0, gt=0, description="Hard deadline for one structured request, all attempts."
    )
    min_attempt_seconds: float = Field(
        default=10.0, gt=0, description="Do not start an attempt with less time than this left."
    )
    health_timeout_seconds: float = Field(default=3.0, gt=0)

    @model_validator(mode="after")
    def _check_budgets(self) -> LLMSettings:
        if self.max_output_tokens + self.context_safety_margin_tokens >= self.num_ctx:
            raise ValueError("max_output_tokens + context_safety_margin_tokens must be < num_ctx")
        if self.min_output_tokens > self.max_output_tokens:
            raise ValueError("min_output_tokens must be <= max_output_tokens")
        if self.min_attempt_seconds > self.total_timeout_seconds:
            raise ValueError("min_attempt_seconds must be <= total_timeout_seconds")
        return self


class SearchSettings(BaseModel):
    """URL discovery only (proofloom/search/). Providers never fetch pages; every result URL is
    fetched, if at all, by the SSRF-safe fetcher."""

    provider: Literal["ddgs", "searxng"] = "ddgs"
    searxng_url: str = Field(
        default="", max_length=512,
        description="Operator-configured base URL (http/https, no credentials, query or "
        "fragment); required for provider 'searxng'. Trusted like the Ollama base_url.",
    )
    searxng_language: str | None = Field(
        default=None, pattern=r"^(all|[a-z]{2,3}(-[A-Z]{2})?)$",
        description="SearXNG 'language' parameter, e.g. 'en' or 'en-US'; unset = instance default.",
    )
    ddgs_backend: str = Field(
        default="duckduckgo", pattern=r"^[a-z][a-z_]{1,31}$",
        description="One fixed ddgs text backend. 'auto' is refused (non-deterministic fan-out).",
    )
    max_results: int = Field(default=10, ge=1, le=25, description="Results requested per query.")
    max_query_chars: int = Field(default=400, ge=1, le=2_000)
    max_response_bytes: int = Field(
        default=2_000_000, ge=64 * 1024, le=10_000_000,
        description="Cap on the decoded SearXNG response body.",
    )
    timeout_seconds: float = Field(
        default=15.0, gt=0, le=120, description="Hard bound per provider attempt."
    )
    region: str = Field(
        default="wt-wt", pattern=r"^[a-z]{2}-[a-z]{2}$", description="'wt-wt' = no region."
    )
    safesearch: Literal["on", "moderate", "off"] = "moderate"
    min_interval_seconds: float = Field(
        default=2.0, ge=0, le=60,
        description="Minimum gap between provider-call starts, per process (rate-limit courtesy).",
    )
    max_retries: int = Field(
        default=1, ge=0, le=2, description="Retries for transient search failures only."
    )
    retry_backoff_seconds: float = Field(
        default=1.0, ge=0, le=10, description="First retry delay; doubles per retry."
    )

    @field_validator("searxng_url")
    @classmethod
    def _check_searxng_url(cls, v: str) -> str:
        # Structural check with urllib.parse (no network-capable import in config; the
        # Stage 2 audit in test_safe_transport.py allowlists those per file).
        v = v.strip()
        if not v:
            return ""
        if any(ord(c) < 0x21 or 0x7F <= ord(c) <= 0x9F for c in v):
            raise ValueError("searxng_url is not a valid URL")
        try:
            parts = urlsplit(v)
            host = parts.hostname
            port = parts.port
        except ValueError as exc:
            raise ValueError("searxng_url is not a valid URL") from exc
        if parts.scheme.lower() not in ("http", "https") or not host:
            raise ValueError("searxng_url must be an http(s) URL with a host")
        if "@" in parts.netloc:
            raise ValueError("searxng_url must not contain credentials")
        if parts.query or parts.fragment or "?" in v or "#" in v:
            raise ValueError("searxng_url must not contain a query or fragment")
        host = f"[{host}]" if ":" in host else host
        authority = host if port is None else f"{host}:{port}"
        return f"{parts.scheme.lower()}://{authority}{parts.path}".rstrip("/")

    @field_validator("ddgs_backend")
    @classmethod
    def _check_backend(cls, v: str) -> str:
        if v == "auto":
            raise ValueError("ddgs_backend must name one fixed backend, not 'auto'")
        return v

    @model_validator(mode="after")
    def _check_provider(self) -> SearchSettings:
        if self.provider == "searxng" and not self.searxng_url:
            raise ValueError("searxng_url must be set when search provider is 'searxng'")
        return self


class FetchSettings(BaseModel):
    """Outbound page fetching. Blocked IP ranges and the content-type allowlist are security
    policy and live in code, not here."""

    user_agent: str = Field(
        default="ProofLoom/0.1 (local research assistant)", min_length=1, max_length=200
    )
    connect_timeout_seconds: float = Field(default=5.0, gt=0)
    read_timeout_seconds: float = Field(default=15.0, gt=0)
    total_timeout_seconds: float = Field(
        default=20.0, gt=0, description="Hard wall-clock bound per fetch, redirects included."
    )
    max_bytes: int = Field(
        default=2_000_000, ge=64 * 1024, le=10_000_000,
        description="Cap on DECODED body bytes (also guards against compression bombs).",
    )
    max_redirects: int = Field(default=3, ge=0, le=10)
    allowed_ports: list[int] = Field(default_factory=lambda: [80, 443], min_length=1)
    respect_robots: bool = True
    robots_timeout_seconds: float = Field(default=5.0, gt=0)
    per_domain_delay_seconds: float = Field(default=1.0, ge=0)
    concurrency: int = Field(default=2, ge=1, le=4)
    cache_ttl_hours: int = Field(
        default=168, ge=0, description="Reuse a stored source this fresh; 0 = always refetch."
    )
    max_text_chars: int = Field(
        default=100_000, ge=1_000, le=500_000,
        description="Extracted text kept per source (DB ceiling: 500 000).",
    )

    @field_validator("allowed_ports")
    @classmethod
    def _check_ports(cls, ports: list[int]) -> list[int]:
        if any(not 1 <= p <= 65535 for p in ports):
            raise ValueError("ports must be between 1 and 65535")
        return ports

    @model_validator(mode="after")
    def _check_timeouts(self) -> FetchSettings:
        if self.total_timeout_seconds < self.read_timeout_seconds:
            raise ValueError("total_timeout_seconds must be >= read_timeout_seconds")
        return self


class EvidenceSettings(BaseModel):
    """Passage selection. Ranking is top-k by RAW BM25 score with a raw > 0 floor (at least one
    query term matched). Normalised scores are within-task ranks, not probabilities."""

    chunk_chars: int = Field(default=800, ge=200, le=4_000)
    chunk_overlap: int = Field(default=150, ge=0)
    max_passages_per_source: int = Field(default=3, ge=1, le=10)
    max_evidence_per_task: int = Field(default=10, ge=1, le=50)
    min_relative_score: float | None = Field(
        default=None, ge=0, le=1,
        description="Optional cut-off as a fraction of the task's best raw score. UNVALIDATED: "
        "disabled by default until evaluated against a labelled dataset.",
    )

    @model_validator(mode="after")
    def _check_overlap(self) -> EvidenceSettings:
        if self.chunk_overlap >= self.chunk_chars:
            raise ValueError("chunk_overlap must be < chunk_chars")
        return self


class LimitSettings(BaseModel):
    max_concurrent_jobs: int = Field(default=1, ge=1)
    max_concurrent_llm_calls: int = Field(
        default=1, ge=1,
        description="Enforced by an asyncio.Semaphore, i.e. PER BACKEND PROCESS only. It does "
        "not coordinate multiple uvicorn workers or containers; across processes only "
        "Ollama's own OLLAMA_NUM_PARALLEL applies.",
    )
    max_revision_iterations: int = Field(default=2, ge=0, le=10)
    max_sources_per_task: int = Field(default=5, ge=1, le=50)
    max_job_seconds: int = Field(default=3600, ge=60)
    max_active_jobs_per_user: int = Field(
        default=3, ge=1, le=20, description="Non-terminal jobs a user may have at once."
    )
    max_fetches_per_task: int = Field(default=12, ge=1, le=50)
    max_task_seconds: int = Field(default=180, ge=30)


class AgentSettings(BaseModel):
    """Phase 4 agents. Cross-group rules (output caps vs. num_ctx, the lease vs. the LLM
    deadline, question length vs. the search query limit) are checked on ``Settings``.
    The critic constants are PROVISIONAL heuristics, not calibrated against labelled data."""

    # planner
    min_questions: int = Field(default=2, ge=1, le=10)
    max_questions: int = Field(default=5, ge=1, le=10)
    max_question_chars: int = Field(default=300, ge=20, le=2_000)
    queries_per_question: int = Field(default=2, ge=1, le=5)
    # researcher / synthesizer
    refine_queries: bool = Field(
        default=False, description="LLM query refinement; keep off for Qwen3 1.7B.")
    synth_max_evidence: int = Field(default=8, ge=1, le=20)
    # critic (provisional, uncalibrated)
    critic_batch_claims: int = Field(default=6, ge=1, le=20)
    critic_approve_score: int = Field(default=70, ge=0, le=100)
    critic_min_coverage: float = Field(default=0.5, ge=0, le=1)
    critic_max_attempts: int = Field(default=2, ge=1, le=5)
    # execution leases (default: llm.total_timeout_seconds + 60)
    lease_seconds: float | None = Field(default=None, gt=0, le=24 * 3600)
    # generation per agent
    planner_max_output_tokens: int = Field(default=768, ge=16)
    synthesizer_max_output_tokens: int = Field(default=768, ge=16)
    writer_max_output_tokens: int = Field(default=896, ge=16)
    critic_max_output_tokens: int = Field(default=640, ge=16)
    planner_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    synthesizer_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    writer_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    critic_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def _check_questions(self) -> AgentSettings:
        if self.min_questions > self.max_questions:
            raise ValueError("min_questions must be <= max_questions")
        return self

    def output_caps(self) -> dict[str, int]:
        return {"planner": self.planner_max_output_tokens,
                "synthesizer": self.synthesizer_max_output_tokens,
                "writer": self.writer_max_output_tokens,
                "critic": self.critic_max_output_tokens}


LEASE_MARGIN_SECONDS = 60.0


def effective_lease_seconds(agents: AgentSettings, llm: LLMSettings) -> float:
    return (agents.lease_seconds if agents.lease_seconds is not None
            else llm.total_timeout_seconds + LEASE_MARGIN_SECONDS)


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
    fetch: FetchSettings = FetchSettings()
    evidence: EvidenceSettings = EvidenceSettings()
    limits: LimitSettings = LimitSettings()
    agents: AgentSettings = AgentSettings()

    @model_validator(mode="after")
    def _check_agents(self) -> Settings:
        a, llm = self.agents, self.llm
        usable = llm.num_ctx - llm.context_safety_margin_tokens
        for agent, cap in a.output_caps().items():
            if cap >= usable:
                raise ValueError(f"agents.{agent}_max_output_tokens must be < num_ctx - margin")
            if cap < llm.min_output_tokens:
                raise ValueError(f"agents.{agent}_max_output_tokens must be >= min_output_tokens")
        # A single LLM call must never outlive its execution lease (plan v6 §4).
        if effective_lease_seconds(a, llm) < llm.total_timeout_seconds + LEASE_MARGIN_SECONDS:
            raise ValueError("agents.lease_seconds must be >= llm.total_timeout_seconds + 60")
        if a.max_question_chars > self.search.max_query_chars:
            raise ValueError("agents.max_question_chars must be <= search.max_query_chars")
        return self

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
