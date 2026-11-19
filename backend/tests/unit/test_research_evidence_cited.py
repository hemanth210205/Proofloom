"""Stage 5 ``evidence_cited`` (plan v6 §3): a new in-place execution of a task whose evidence is
cited by a report is refused, nothing is deleted; resume is unaffected; uncited reruns work.
FakeStore end-to-end, plus SqlAcquisitionStore.begin_execution with recording repositories."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import exc as sa_exc

from proofloom.database.models.enums import TaskStatus
from proofloom.research import sql_store
from proofloom.research.sql_store import CITED_EVIDENCE_FK, SqlAcquisitionStore
from proofloom.research.store import TaskNotRunnableError
from proofloom.research.types import TaskContext
from tests.unit.research_fakes import FakeStore

NOW = datetime(2026, 11, 6, tzinfo=UTC)


def no_events(ctx: TaskContext) -> list[Any]:
    return []


def seeded_store() -> tuple[FakeStore, uuid.UUID, Any]:
    store = FakeStore()
    owner = uuid.uuid4()
    task = store.add_task(owner, "q")
    task.status = TaskStatus.COMPLETED
    task.result_summary = {"execution": 1, "state": "finished", "status": "completed",
                           "reason": None, "partial": False, "counts": {},
                           "evidence_inserted": 1, "shared_passages": 0}
    store.task_sources[(task.id, "a" * 64)] = {
        "url_hash": "a" * 64, "source_id": uuid.uuid4(), "status": "fetched", "search_rank": 1,
        "url": "https://a.example/", "provider": "fake", "search_query": "q", "reason": None}
    store.evidence.append({"job_id": task.job_id, "task_id": task.id,
                           "source_id": store.task_sources[(task.id, "a" * 64)]["source_id"],
                           "passage": "p", "passage_hash": "b" * 64})
    return store, owner, task


async def test_rerun_with_cited_evidence_is_refused_and_nothing_is_deleted() -> None:
    store, owner, task = seeded_store()
    store.cite(store.evidence[0])
    before = (dict(store.task_sources), list(store.evidence), dict(task.result_summary))
    with pytest.raises(TaskNotRunnableError, match="evidence_cited"):
        await store.begin_execution(owner, task.id, rerun=True, now=NOW, events_for=no_events)
    assert (dict(store.task_sources), list(store.evidence), dict(task.result_summary)) == before
    assert task.status is TaskStatus.COMPLETED


async def test_rerun_without_citations_still_starts_a_new_execution() -> None:
    store, owner, task = seeded_store()
    ctx = await store.begin_execution(owner, task.id, rerun=True, now=NOW, events_for=no_events)
    assert isinstance(ctx, TaskContext) and ctx.execution == 2
    assert store.evidence_for(task.id) == []


async def test_resume_is_unaffected_by_citations() -> None:
    store, owner, task = seeded_store()
    store.cite(store.evidence[0])
    task.status = TaskStatus.RUNNING
    task.result_summary = {"execution": 1, "state": "running", "searched": True}
    ctx = await store.begin_execution(owner, task.id, rerun=False, now=NOW,
                                      events_for=no_events)
    assert isinstance(ctx, TaskContext) and ctx.resumed and ctx.execution == 1
    assert len(store.evidence_for(task.id)) == 1


async def test_finished_task_without_rerun_returns_the_stored_report() -> None:
    store, owner, task = seeded_store()
    store.cite(store.evidence[0])
    report = await store.begin_execution(owner, task.id, rerun=False, now=NOW,
                                         events_for=no_events)
    assert not isinstance(report, TaskContext)


# ---------------------------------------------------------------- SqlAcquisitionStore


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def begin(self) -> _Session:
        return self


def _integrity(constraint: str) -> sa_exc.IntegrityError:
    orig = Exception("driver text")
    orig.diag = SimpleNamespace(constraint_name=constraint)  # type: ignore[attr-defined]
    return sa_exc.IntegrityError("DELETE FROM task_sources ...", {}, orig)


def _install(monkeypatch: pytest.MonkeyPatch, *, cited: bool,
             delete_error: Exception | None = None) -> list[str]:
    calls: list[str] = []
    task = SimpleNamespace(id=uuid.uuid4(), job_id=uuid.uuid4(), status=TaskStatus.COMPLETED,
                           result_summary={"execution": 1}, question="q", iteration=0,
                           error=None, started_at=None, completed_at=None)

    class Research:
        def __init__(self, s: Any) -> None: ...
        async def get_task_for_owner(self, owner: uuid.UUID, task_id: uuid.UUID, *,
                                     lock: bool = False) -> Any:
            calls.append("lock_task")
            return task

    class Evidence:
        def __init__(self, s: Any) -> None: ...
        async def cited_for_task(self, task_id: uuid.UUID) -> bool:
            calls.append("cited_check")
            return cited

    class Links:
        def __init__(self, s: Any) -> None: ...
        async def delete_for_task(self, task_id: uuid.UUID) -> None:
            calls.append("delete")
            if delete_error is not None:
                raise delete_error

    class Events:
        def __init__(self, s: Any) -> None: ...
        async def append(self, job_id: uuid.UUID, rows: Any) -> int:
            calls.append("events")
            return 0

    for name, fake in (("ResearchRepository", Research), ("EvidenceRepository", Evidence),
                       ("TaskSourceRepository", Links), ("EventRepository", Events)):
        monkeypatch.setattr(sql_store, name, fake)
    return calls


def _store() -> SqlAcquisitionStore:
    return SqlAcquisitionStore(lambda: _Session())  # type: ignore[arg-type,return-value]


async def test_sql_store_checks_citations_before_deleting(
        monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install(monkeypatch, cited=True)
    with pytest.raises(TaskNotRunnableError, match="evidence_cited"):
        await _store().begin_execution(uuid.uuid4(), uuid.uuid4(), rerun=True, now=NOW,
                                       events_for=no_events)
    assert calls == ["lock_task", "cited_check"]


async def test_sql_store_maps_a_racing_citation_fk_violation(
        monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install(monkeypatch, cited=False, delete_error=_integrity(CITED_EVIDENCE_FK))
    with pytest.raises(TaskNotRunnableError, match="evidence_cited") as info:
        await _store().begin_execution(uuid.uuid4(), uuid.uuid4(), rerun=True, now=NOW,
                                       events_for=no_events)
    assert info.value.__cause__ is None
    assert calls == ["lock_task", "cited_check", "delete"]


async def test_sql_store_maps_the_deferred_citation_fk_violation_at_commit(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The citation FK is DEFERRED: a racing citation surfaces when the transaction commits."""
    calls = _install(monkeypatch, cited=False)

    class CommitFails(_Session):
        async def __aexit__(self, *exc: object) -> None:
            if exc[0] is None:
                raise _integrity(CITED_EVIDENCE_FK)

    store = SqlAcquisitionStore(lambda: CommitFails())  # type: ignore[arg-type,return-value]
    with pytest.raises(TaskNotRunnableError, match="evidence_cited"):
        await store.begin_execution(uuid.uuid4(), uuid.uuid4(), rerun=True, now=NOW,
                                    events_for=no_events)
    assert calls == ["lock_task", "cited_check", "delete", "events"]


async def test_sql_store_reraises_other_integrity_errors(
        monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, cited=False, delete_error=_integrity("some_other_fk"))
    with pytest.raises(sa_exc.IntegrityError):
        await _store().begin_execution(uuid.uuid4(), uuid.uuid4(), rerun=True, now=NOW,
                                       events_for=no_events)


async def test_sql_store_uncited_rerun_deletes_and_starts(
        monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install(monkeypatch, cited=False)
    ctx = await _store().begin_execution(uuid.uuid4(), uuid.uuid4(), rerun=True, now=NOW,
                                         events_for=no_events)
    assert isinstance(ctx, TaskContext) and ctx.execution == 2
    assert calls == ["lock_task", "cited_check", "delete", "events"]
