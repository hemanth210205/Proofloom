"""Citation snapshots (plan v6 §3.4).

A revision cites only through its own snapshot, copied from the database inside the Writer's
REPEATABLE READ finish transaction (Stage 4.5, with the locks of §3.2). After commit the revision
is independent of later source refetches or purges.

Provenance is NULL-safe and never treats missing data as a match:

* ``unknown``: the passage's source-text hash is missing or malformed, or the source has no
  content hash.
* ``source_changed``: both hashes are present and differ (``IS DISTINCT FROM``). The metadata
  comes from a later fetch than the passage.
* ``same_text``: both are present and equal.

``provenance()`` mirrors ``PROVENANCE_SQL``'s CASE exactly. The SQL is the authoritative
version used by ``SqlAgentStore`` (Stage 4.1+). It uses a CTE because PostgreSQL does not
allow a SELECT-list alias to be referenced in the same SELECT list.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from typing import Any

HEX64 = re.compile(r"^[0-9a-f]{64}$")


class Provenance(StrEnum):
    SAME_TEXT = "same_text"
    SOURCE_CHANGED = "source_changed"
    UNKNOWN = "unknown"


def provenance(evidence_source_hash: object, source_content_hash: object) -> Provenance:
    """Python twin of the SQL CASE in ``PROVENANCE_SQL`` (keep them identical)."""
    if (not isinstance(evidence_source_hash, str) or HEX64.fullmatch(evidence_source_hash) is None
            or source_content_hash is None):
        return Provenance.UNKNOWN
    if evidence_source_hash != source_content_hash:      # IS DISTINCT FROM (both non-NULL)
        return Provenance.SOURCE_CHANGED
    return Provenance.SAME_TEXT


# Authoritative query (Stage 4.1+). Run only AFTER the §3.2 lock steps, at REPEATABLE READ.
PROVENANCE_SQL = """
WITH cited AS (
  SELECT e.id AS evidence_id, e.job_id, e.task_id, e.source_id, e.passage, e.passage_hash,
         e.created_at AS evidence_collected_at,
         e.extraction_metadata ->> 'source_content_hash' AS evidence_source_hash,
         s.content_hash AS source_content_hash_at_write,
         s.url, s.title, s.domain, s.publication_date, s.retrieved_at
  FROM evidence e JOIN sources s ON s.id = e.source_id
  WHERE e.id = ANY(:cited)
)
SELECT cited.*,
       CASE
         WHEN evidence_source_hash IS NULL
           OR evidence_source_hash !~ '^[0-9a-f]{64}$'
           OR source_content_hash_at_write IS NULL THEN 'unknown'
         WHEN evidence_source_hash IS DISTINCT FROM source_content_hash_at_write
           THEN 'source_changed'
         ELSE 'same_text'
       END AS provenance
FROM cited
ORDER BY evidence_id
"""


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime | date):
        return value.isoformat()
    return str(value)


@dataclass(frozen=True, slots=True)
class CitationSnapshot:
    evidence_id: uuid.UUID
    task_id: uuid.UUID
    source_id: uuid.UUID
    passage_hash: str
    evidence_source_hash: str | None
    source_content_hash_at_write: str | None
    url: str
    title: str | None
    domain: str
    publication_date: str | None
    retrieved_at: str | None
    evidence_collected_at: str | None
    provenance: Provenance

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> CitationSnapshot:
        """From a ``PROVENANCE_SQL`` row (or an equivalent mapping). Provenance is recomputed
        and must agree with a ``provenance`` column if one is present."""
        computed = provenance(row.get("evidence_source_hash"),
                              row.get("source_content_hash_at_write"))
        given = row.get("provenance")
        if given is not None and Provenance(given) is not computed:
            raise ValueError("provenance_mismatch")
        ehash = row.get("evidence_source_hash")
        return cls(
            evidence_id=uuid.UUID(str(row["evidence_id"])), task_id=uuid.UUID(str(row["task_id"])),
            source_id=uuid.UUID(str(row["source_id"])), passage_hash=str(row["passage_hash"]),
            evidence_source_hash=ehash if isinstance(ehash, str) else None,
            source_content_hash_at_write=row.get("source_content_hash_at_write"),
            url=str(row["url"]), title=row.get("title"), domain=str(row["domain"]),
            publication_date=_iso(row.get("publication_date")),
            retrieved_at=_iso(row.get("retrieved_at")),
            evidence_collected_at=_iso(row.get("evidence_collected_at")), provenance=computed)

    def to_json(self) -> dict[str, Any]:
        return {"evidence_id": str(self.evidence_id), "task_id": str(self.task_id),
                "source_id": str(self.source_id), "passage_hash": self.passage_hash,
                "evidence_source_hash": self.evidence_source_hash,
                "source_content_hash_at_write": self.source_content_hash_at_write,
                "url": self.url, "title": self.title, "domain": self.domain,
                "publication_date": self.publication_date, "retrieved_at": self.retrieved_at,
                "evidence_collected_at": self.evidence_collected_at,
                "provenance": self.provenance.value}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> CitationSnapshot:
        return cls.from_row(data)


def number_sources(cited_refs_in_order: Iterable[str],
                   citations: Mapping[str, CitationSnapshot]) -> dict[uuid.UUID, int]:
    """Citation numbers per SOURCE in order of first use; several evidence rows of one source
    share a number. Unknown refs raise KeyError (the caller treats it as critical)."""
    numbers: dict[uuid.UUID, int] = {}
    for ref in cited_refs_in_order:
        source = citations[ref].source_id
        if source not in numbers:
            numbers[source] = len(numbers) + 1
    return numbers
