"""Evidence references (plan v6 §3).

* Task-local refs ``E1..En`` are issued per Synthesizer call, in the call's deterministic packed
  order, and stored as ``TaskRefMap`` (``ref → evidence UUID``).
* Job-wide refs ``T{t}-E{n}`` are used by the Writer. ``t`` is the 1-based position of the
  task's question in the approved plan, ``n`` the task-local index. The job map is a pure
  function of persisted task maps, so refs are unique by construction.
* Per-call output schemas constrain refs with ``Literal`` enums (``ref_literal``), so unknown
  refs fail schema validation inside ``LLMService`` (its normal correction/retry path).
* ``resolve`` turns refs into evidence UUIDs. ``check_ownership`` verifies each UUID against its
  (job, task) as read from the database. Unknown → ``RefError``; another job/task →
  ``ForeignRefError``.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from proofloom.agents.errors import ForeignRefError, RefError

LOCAL_REF = re.compile(r"^E([1-9][0-9]{0,3})$")
JOB_REF = re.compile(r"^T([1-9][0-9]{0,2})-E([1-9][0-9]{0,3})$")
MAX_REFS = 9_999


def local_ref(n: int) -> str:
    if not 1 <= n <= MAX_REFS:
        raise ValueError("ref index out of range")
    return f"E{n}"


def job_ref(task_position: int, local: str) -> str:
    m = LOCAL_REF.match(local)
    if m is None or not 1 <= task_position <= 999:
        raise RefError()
    return f"T{task_position}-{local}"


@dataclass(frozen=True, slots=True)
class TaskRefMap:
    """``E{n}`` → evidence UUID for ONE task's synthesis."""

    refs: tuple[tuple[str, uuid.UUID], ...]

    @classmethod
    def issue(cls, evidence_ids: Sequence[uuid.UUID]) -> TaskRefMap:
        if len(set(evidence_ids)) != len(evidence_ids):
            raise RefError("duplicate_evidence")
        return cls(tuple((local_ref(i), eid) for i, eid in enumerate(evidence_ids, start=1)))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(r for r, _ in self.refs)

    def resolve(self, ref: str) -> uuid.UUID:
        for name, eid in self.refs:
            if name == ref:
                return eid
        raise RefError()

    def to_json(self) -> dict[str, str]:
        return {r: str(e) for r, e in self.refs}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> TaskRefMap:
        """Strict: keys must be exactly E1..En (contiguous), values distinct UUIDs."""
        if not isinstance(data, Mapping) or not data:
            raise RefError("invalid_ref_map")
        try:
            pairs = sorted(((int(LOCAL_REF.match(k).group(1)), uuid.UUID(str(v)))  # type: ignore[union-attr]
                            for k, v in data.items()), key=lambda p: p[0])
        except (AttributeError, TypeError, ValueError):
            raise RefError("invalid_ref_map") from None
        if [n for n, _ in pairs] != list(range(1, len(pairs) + 1)):
            raise RefError("invalid_ref_map")
        return cls.issue([e for _, e in pairs])


@dataclass(frozen=True, slots=True)
class JobRefEntry:
    ref: str
    task_position: int
    task_id: uuid.UUID
    local_ref: str
    evidence_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class JobRefMap:
    entries: tuple[JobRefEntry, ...]

    @classmethod
    def build(cls, tasks: Iterable[tuple[int, uuid.UUID, TaskRefMap, Iterable[str] | None]],
              ) -> JobRefMap:
        """``tasks``: (plan position t, task id, its ref map, local refs to expose or None=all).
        Positions and task ids must be unique; each exposed ref must exist in its map."""
        entries: list[JobRefEntry] = []
        positions: set[int] = set()
        task_ids: set[uuid.UUID] = set()
        evidence_seen: set[uuid.UUID] = set()
        for position, task_id, ref_map, exposed in sorted(tasks, key=lambda t: t[0]):
            if position in positions or task_id in task_ids:
                raise RefError("ambiguous_task")
            positions.add(position)
            task_ids.add(task_id)
            names = ref_map.names if exposed is None else tuple(
                sorted(set(exposed), key=lambda r: int(r[1:]) if LOCAL_REF.match(r) else -1))
            for name in names:
                evidence_id = ref_map.resolve(name)               # RefError if unknown
                if evidence_id in evidence_seen:
                    raise RefError("ambiguous_evidence")
                evidence_seen.add(evidence_id)
                entries.append(JobRefEntry(job_ref(position, name), position, task_id, name,
                                           evidence_id))
        return cls(tuple(entries))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(e.ref for e in self.entries)

    def names_for_task(self, position: int) -> tuple[str, ...]:
        return tuple(e.ref for e in self.entries if e.task_position == position)

    def resolve(self, ref: str) -> JobRefEntry:
        if not isinstance(ref, str) or JOB_REF.match(ref) is None:
            raise RefError()
        for entry in self.entries:
            if entry.ref == ref:
                return entry
        raise RefError()

    def to_json(self) -> dict[str, dict[str, Any]]:
        return {e.ref: {"task_position": e.task_position, "task_id": str(e.task_id),
                        "local_ref": e.local_ref, "evidence_id": str(e.evidence_id)}
                for e in self.entries}


def ref_literal(allowed: Sequence[str]) -> Any:
    """A ``Literal`` type of exactly ``allowed`` (non-empty, unique, validated ref syntax), for
    building per-call output schemas with ``pydantic.create_model``."""
    if not allowed:
        raise RefError("no_refs")
    if len(set(allowed)) != len(allowed):
        raise RefError("duplicate_ref")
    for ref in allowed:
        if not (LOCAL_REF.match(ref) or JOB_REF.match(ref)):
            raise RefError()
    return Literal[tuple(allowed)]  # type: ignore[valid-type]


def check_ownership(resolved: Mapping[uuid.UUID, uuid.UUID],
                    rows: Mapping[uuid.UUID, tuple[uuid.UUID, uuid.UUID]], *,
                    job_id: uuid.UUID) -> None:
    """``resolved``: evidence id → expected task id. ``rows``: evidence id → (job id, task id)
    as read from the database. Missing → RefError; other job/task → ForeignRefError."""
    for evidence_id, task_id in resolved.items():
        row = rows.get(evidence_id)
        if row is None:
            raise RefError()
        if row != (job_id, task_id):
            raise ForeignRefError()
