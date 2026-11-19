"""Source lock order (plan v6 §3.2): Stage 5 upserts sources ONE ROW PER STATEMENT,
sequentially, in ascending url_hash order (= PostgreSQL COLLATE "C"); the Writer locks with
ORDER BY url_hash COLLATE "C". Static (AST/grep/compile) plus an offline behaviour check of
SqlAcquisitionStore.finish_execution with recording repositories."""

from __future__ import annotations

import ast
import hashlib
import inspect
import re
import textwrap
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from proofloom.database.models.enums import SourceType, TaskStatus
from proofloom.database.repositories import reports as reports_repo
from proofloom.database.repositories.sources import SourceRepository
from proofloom.research import sql_store
from proofloom.research.sql_store import SqlAcquisitionStore, source_lock_key
from proofloom.research.types import SourceRow, TaskContext

PROOFLOOM = Path(sql_store.__file__).resolve().parents[1]


def _hex(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_source_repository_has_no_bulk_upsert() -> None:
    public = {n for n, v in vars(SourceRepository).items()
              if callable(v) and not n.startswith("_")}
    assert public == {"fresh", "upsert", "ids_for", "purge_text"}
    src = inspect.getsource(SourceRepository.upsert)
    assert "values(**values)" in src                      # exactly one row per statement


def test_finish_execution_upserts_inside_a_loop_over_url_hash_sorted_sources() -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(SqlAcquisitionStore.finish_execution)))
    upsert_loops = []
    for node in ast.walk(tree):
        if isinstance(node, ast.For | ast.AsyncFor):
            body_src = ast.unparse(node)
            if ".upsert(" in body_src:
                upsert_loops.append(node)
    assert len(upsert_loops) == 1
    loop = upsert_loops[0]
    it = loop.iter
    assert isinstance(it, ast.Call) and ast.unparse(it.func) == "sorted"
    assert ast.unparse(it.args[0]) == "sources"
    assert [ast.unparse(k.value) for k in it.keywords if k.arg == "key"] == ["source_lock_key"]
    # no other upsert call outside that loop
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and ast.unparse(n.func).endswith(".upsert")]
    assert len(calls) == 1
    row = SimpleNamespace(url_hash="ab" * 32)
    assert source_lock_key(row) == "ab" * 32                # type: ignore[arg-type]


def test_no_multi_row_source_insert_anywhere() -> None:
    pattern = re.compile(r"insert\(\s*Source\s*\)")
    hits: list[str] = []
    for path in PROOFLOOM.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for m in pattern.finditer(text):
            tail = text[m.end():m.end() + 40]
            hits.append(f"{path.name}:{tail.split()[0]}")
            assert ".values(**values)" in tail, f"source insert must be single-row: {path}"
    assert hits == ["sources.py:.values(**values)"]


def test_python_order_equals_collate_c_for_lower_hex() -> None:
    hashes = [_hex(f"c{i}") for i in range(200)]
    assert sorted(hashes) == sorted(hashes, key=lambda s: s.encode("ascii"))
    assert all(h == h.lower() and len(h) == 64 for h in hashes)


def test_writer_source_lock_orders_by_url_hash_collate_c() -> None:
    sql = str(reports_repo.lock_sources_stmt([uuid.uuid4()]).compile(
        dialect=postgresql.dialect()))
    assert 'ORDER BY sources.url_hash COLLATE "C" FOR SHARE' in " ".join(sql.split())


# ---------------------------------------------------------------- behaviour, offline


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def begin(self) -> _Session:
        return self


def _row(url_hash: str) -> SourceRow:
    return SourceRow(url=f"https://x.example/{url_hash[:4]}", normalized_url="n",
                     url_hash=url_hash, title=None, domain="x.example", publication_date=None,
                     retrieved_at=datetime(2026, 11, 6, tzinfo=UTC), content_hash="0" * 64,
                     source_type=SourceType.OTHER, source_quality_metadata={},
                     content_text="t", fetch_metadata={})


@pytest.mark.parametrize("seed", range(5))
async def test_finish_execution_upserts_in_ascending_url_hash_order(
        monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    order: list[str] = []
    task = SimpleNamespace(id=uuid.uuid4(), job_id=uuid.uuid4(), status=TaskStatus.RUNNING,
                           result_summary={"execution": 1}, error=None, completed_at=None)

    class Research:
        def __init__(self, s: Any) -> None: ...
        async def lock_task(self, task_id: uuid.UUID) -> Any:
            return task

    class Sources:
        def __init__(self, s: Any) -> None: ...
        async def upsert(self, row: SourceRow) -> uuid.UUID:
            order.append(row.url_hash)
            return uuid.uuid4()

        async def ids_for(self, hashes: Any) -> dict[str, uuid.UUID]:
            return {}

    class Links:
        def __init__(self, s: Any) -> None: ...
        async def list_for_task(self, task_id: uuid.UUID) -> list[Any]:
            return []

        async def set_evidence_counts(self, task_id: uuid.UUID, counts: Any) -> None: ...

    class Evidence:
        def __init__(self, s: Any) -> None: ...
        async def insert_ignoring_duplicates(self, **kw: Any) -> set[Any]:
            return set()

    class Events:
        def __init__(self, s: Any) -> None: ...
        async def append(self, job_id: uuid.UUID, rows: Any) -> int:
            return 0

    for name, fake in (("ResearchRepository", Research), ("SourceRepository", Sources),
                       ("TaskSourceRepository", Links), ("EvidenceRepository", Evidence),
                       ("EventRepository", Events)):
        monkeypatch.setattr(sql_store, name, fake)
    hashes = [_hex(f"{seed}:{i}") for i in range(8)]
    rows = sorted((_row(h) for h in hashes), key=lambda r: _hex(f"shuffle{seed}{r.url_hash}"))
    assert [r.url_hash for r in rows] != sorted(hashes)     # really unsorted input
    store = SqlAcquisitionStore(lambda: _Session())  # type: ignore[arg-type,return-value]
    ctx = TaskContext(uuid.uuid4(), task.job_id, task.id, "q", 0, 1, False, True)
    await store.finish_execution(ctx, now=datetime(2026, 11, 6, tzinfo=UTC),
                                 status=TaskStatus.COMPLETED, error=None, sources=rows,
                                 outcomes=[], evidence=[], summary_after=lambda r: {},
                                 events_after=lambda r: [])
    assert order == sorted(hashes)


# ====================================================================== approval binding locks


def _sql(stmt: Any) -> str:
    return str(stmt.compile(dialect=postgresql.dialect(),
                            compile_kwargs={"literal_binds": False})).upper()


def test_binding_reads_lock_in_the_global_order() -> None:
    from proofloom.database.repositories import binding as b
    job = _sql(b.job_inputs_stmt(uuid.uuid4(), lock=True))
    assert "FOR NO KEY UPDATE" in job                                # (1) the job row
    tasks = _sql(b.job_tasks_stmt(uuid.uuid4(), lock=True))
    assert tasks.rstrip().endswith("FOR SHARE") and "ORDER BY RESEARCH_TASKS.ID" in tasks  # (2)
    assert "FOR " not in _sql(b.job_tasks_stmt(uuid.uuid4(), lock=False))   # snapshot reads
    withdraw = _sql(b.withdraw_stmt(uuid.uuid4(), 3))
    assert "REPORTS.APPROVED_VERSION =" in withdraw and "REPORTS.CURRENT_VERSION =" in withdraw


def test_no_agent_code_takes_a_task_lock_before_the_job_lock() -> None:
    """Writer finish, Critic guard / finish and reconcile: the job lock (the store's parent
    lock or ``job_inputs(lock=True)``) precedes ``tasks(..., lock=True)``; evidence locks come
    after the task locks."""
    from proofloom.agents import approval, critic
    from proofloom.agents import sql_store as agent_store
    for src in (inspect.getsource(agent_store._locked_binding),
                inspect.getsource(critic.CriticDomain.apply),
                inspect.getsource(critic.SqlCriticStore.start_guard),
                inspect.getsource(approval.evaluate)):
        assert "lock=True" in src or "lock=lock" in src
        if "lock_cited_evidence" in src:
            assert src.index("tasks(") < src.index("lock_cited_evidence")
    start = inspect.getsource(agent_store.SqlAgentStore.start)
    assert start.index("_lock_parent") < start.index("await guard(session)") \
        < start.index("runs_for_scope")
    reconcile = inspect.getsource(approval.SqlApprovalStore.reconcile)
    assert "lock=True" in reconcile and reconcile.index("job_inputs") < \
        reconcile.index("withdraw_if_invalid")
    apply_src = inspect.getsource(agent_store.WriterDomain.apply)
    assert apply_src.index("_locked_binding") < apply_src.index("lock_cited_evidence") \
        < apply_src.index("lock_sources")
