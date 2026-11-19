"""The search-provider protocol.

A provider DISCOVERS URLs. It sends the query to its one configured endpoint and returns the
raw items it parsed. It must not fetch result pages, resolve result hosts, follow result URLs,
or normalise (``normalize.normalize_hits`` does that, in the service). Errors are raised as
``proofloom.search.errors.SearchError`` subclasses with sanitised reason codes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from proofloom.search.types import RawHit


@runtime_checkable
class SearchProvider(Protocol):
    name: str
    # Hosts of the provider itself; result URLs on them (ads, internal links) are dropped.
    internal_hosts: frozenset[str]
    # Whether an attempt cut off by the service deadline may be retried. False when the
    # provider's worker keeps running after the deadline (ddgs: a thread cannot be killed).
    timeouts_retryable: bool

    async def search(self, query: str, *, max_results: int) -> Sequence[RawHit]: ...

    async def aclose(self) -> None: ...
