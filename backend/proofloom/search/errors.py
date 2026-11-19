"""Search errors. Every message is a fixed reason code: never the query, a URL, or text from a
provider exception (those can echo the query or internal addresses). Provider exceptions are
re-raised ``from None`` so their text does not travel with the traceback either.

``retryable`` is decided where the failure is understood (the provider adapter); the service only
retries errors that say so explicitly.
"""

from __future__ import annotations


class SearchError(Exception):
    """Base class. ``reason`` is a short stable code (logged and safe to persist)."""

    default_retryable = False

    def __init__(self, reason: str, *, status: int | None = None,
                 retryable: bool | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status
        self.retryable = self.default_retryable if retryable is None else retryable

    def __repr__(self) -> str:
        return f"{type(self).__name__}(reason={self.reason!r}, status={self.status!r})"


class SearchConfigError(SearchError):
    """Misconfiguration (missing URL, JSON format disabled, unaudited dependency). Never retried."""


class SearchQueryError(SearchError):
    """The query itself is unusable (empty, too long, control characters). Never retried."""


class SearchUnavailableError(SearchError):
    """The provider cannot be reached right now (connection refused/reset)."""

    default_retryable = True


class SearchTimeoutError(SearchError):
    """An attempt exceeded its time bound."""

    default_retryable = True


class SearchRateLimitedError(SearchError):
    """The upstream engine throttled us (HTTP 429, ddgs rate-limit)."""

    default_retryable = True


class SearchProviderError(SearchError):
    """Bad status, redirect, malformed or oversized payload. Not retried unless marked (5xx)."""


class SearchBusyError(SearchError):
    """A previous call's worker is still running after its deadline. Never retried."""


class SearchClosedError(SearchError):
    """The provider or service has been closed. Never retried."""
