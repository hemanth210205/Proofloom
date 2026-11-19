"""Migration 0003, statically (no database): the upgrade follows plan v6 §7 step by step,
the backfill/validation SQL is v6's, every abort reports counts only, the FK matrix and
triggers are exact, the downgrade reverses everything, and the models mirror the migration
(the offline counterpart of test_no_model_drift, which runs at the integration gate)."""

from __future__ import annotations

import importlib.util
import io
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory

import proofloom.database.models  # noqa: F401  (registers tables)
from proofloom.database.base import Base

VERSIONS = Path(__file__).resolve().parents[2] / "migrations" / "versions"


def load(name: str) -> ModuleType:
    (path,) = VERSIONS.glob(f"*_{name}_*.py")
    spec = importlib.util.spec_from_file_location(f"mig_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RecordingOp:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    @staticmethod
    def f(name: str) -> str:
        return name

    def __getattr__(self, name: str) -> Any:
        def record(*args: Any, **kwargs: Any) -> None:
            self.calls.append((name, args, kwargs))
        return record


@pytest.fixture(scope="module")
def mig() -> ModuleType:
    return load("0003")


def run(mig: ModuleType, direction: str) -> list[tuple[str, tuple[Any, ...], dict[str, Any]]]:
    rec = RecordingOp()
    original = mig.op
    mig.op = rec
    try:
        getattr(mig, direction)()
    finally:
        mig.op = original
    return rec.calls


def norm(sql: str) -> str:
    return " ".join(sql.split())


def test_revision_chain_has_a_single_head(mig: ModuleType) -> None:
    assert (mig.revision, mig.down_revision) == ("0003", "0002")
    scripts = ScriptDirectory(str(VERSIONS.parent))        # reads files only, no database
    assert scripts.get_heads() == ["0003"]
    chain = [s.revision for s in scripts.walk_revisions()]
    assert chain == ["0003", "0002", "0001"]


def test_upgrade_follows_the_v6_order(mig: ModuleType) -> None:
    calls = run(mig, "upgrade")
    executes = [norm(a[0]) for n, a, _ in calls if n == "execute"]
    assert calls[0] == ("execute", (mig.LOCK_SQL,), {})
    assert norm(mig.LOCK_SQL) == ("LOCK TABLE reports, report_revisions, research_claims, "
                                  "claim_evidence, evidence IN SHARE ROW EXCLUSIVE MODE")
    names = [n for n, _, _ in calls]
    first = names.index
    # 2. nullable columns, THEN the parent uniques (a unique may name a new column), all
    #    before any backfill
    assert names[1:7] == ["add_column"] * 6
    assert names[7:11] == ["create_unique_constraint"] * 4
    existing = {(t.name, c.name) for t in Base.metadata.tables.values() for c in t.columns}
    for _, (_, table, cols), _ in calls[7:11]:
        for col in cols:                       # 0002 columns or ones added just before
            assert (table, col) in existing
    adds = [c for c in calls if c[0] == "add_column"]
    assert all(c[1][1].nullable for c in adds)
    assert {(c[1][0], c[1][1].name) for c in adds} == {
        ("research_claims", "job_id"), ("claim_evidence", "job_id"),
        ("reports", "approved_version"), ("agent_runs", "execution_key"),
        ("agent_runs", "lease_token"), ("agent_runs", "lease_expires_at")}
    # 3.-6. backfill → validate → backfill → validate, in that order
    assert executes[1:5] == [norm(mig.BACKFILL_CLAIMS_SQL), norm(mig.VALIDATE_CLAIMS_SQL),
                             norm(mig.BACKFILL_CITATIONS_SQL), norm(mig.VALIDATE_CITATIONS_SQL)]
    last_add = max(i for i, n in enumerate(names) if n == "add_column")
    first_backfill = next(i for i, c in enumerate(calls)
                          if c[0] == "execute" and c[1][0] == mig.BACKFILL_CLAIMS_SQL)
    assert last_add < first_backfill
    # 7. NOT NULL after validation, 8. constraints after NOT NULL
    alters = [i for i, n in enumerate(names) if n == "alter_column"]
    assert [calls[i][1][:2] for i in alters] == [("research_claims", "job_id"),
                                                 ("claim_evidence", "job_id")]
    assert all(calls[i][2]["nullable"] is False for i in alters)
    validate_last = next(i for i, c in enumerate(calls)
                         if c[0] == "execute" and c[1][0] == mig.VALIDATE_CITATIONS_SQL)
    assert validate_last < alters[0]
    assert alters[-1] < first("create_foreign_key") < first("drop_constraint")
    assert first("drop_constraint") < first("create_index") < first("create_check_constraint")
    assert executes[-4:] == [norm(mig.EVIDENCE_FUNCTION_SQL), norm(mig.EVIDENCE_TRIGGER_SQL),
                             norm(mig.REVISION_FUNCTION_SQL), norm(mig.REVISION_TRIGGER_SQL)]


def test_backfill_sql_is_v6(mig: ModuleType) -> None:
    assert norm(mig.BACKFILL_CLAIMS_SQL) == (
        "UPDATE research_claims rc SET job_id = r.job_id FROM reports r "
        "WHERE r.id = rc.report_id")
    assert norm(mig.BACKFILL_CITATIONS_SQL) == (
        "UPDATE claim_evidence ce SET job_id = rc.job_id FROM research_claims rc "
        "WHERE rc.id = ce.claim_id")


def test_validation_blocks_cover_v6_checks_and_report_counts_only(mig: ModuleType) -> None:
    claims, cites = norm(mig.VALIDATE_CLAIMS_SQL), norm(mig.VALIDATE_CITATIONS_SQL)
    for fragment in ("LEFT JOIN reports r ON r.id = rc.report_id WHERE r.id IS NULL",
                     "FROM research_claims WHERE job_id IS NULL",
                     "LEFT JOIN report_revisions rv ON rv.id = rc.revision_id WHERE rv.id IS NULL",
                     "JOIN report_revisions rv ON rv.id = rc.revision_id "
                     "WHERE rv.report_id <> rc.report_id"):
        assert fragment in claims
    for fragment in ("LEFT JOIN research_claims rc ON rc.id = ce.claim_id WHERE rc.id IS NULL",
                     "FROM claim_evidence WHERE job_id IS NULL",
                     "LEFT JOIN evidence e ON e.id = ce.evidence_id WHERE e.id IS NULL",
                     "JOIN evidence e ON e.id = ce.evidence_id WHERE e.job_id <> ce.job_id"):
        assert fragment in cites
    for block in (mig.VALIDATE_CLAIMS_SQL, mig.VALIDATE_CITATIONS_SQL):
        raises = re.findall(r"RAISE EXCEPTION '([^']*)', (\w+);", block)
        assert len(raises) == 4 == block.count("RAISE EXCEPTION")
        for message, arg in raises:
            assert message.startswith("0003: % ") and message.count("%") == 1
            assert arg == "n"                                  # a count, never row data
        assert block.count("SELECT count(*) INTO n") == 4


V6_FK_MATRIX = {
    ("fk_research_claims_report_job", "research_claims", ("report_id", "job_id"),
     "reports", ("id", "job_id"), "CASCADE"),
    ("fk_research_claims_revision_report", "research_claims", ("revision_id", "report_id"),
     "report_revisions", ("id", "report_id"), "CASCADE"),
    ("fk_claim_evidence_claim_job", "claim_evidence", ("claim_id", "job_id"),
     "research_claims", ("id", "job_id"), "CASCADE"),
    ("fk_claim_evidence_evidence_job", "claim_evidence", ("evidence_id", "job_id"),
     "evidence", ("id", "job_id"), None),
    ("fk_reports_approved_revision", "reports", ("id", "approved_version"),
     "report_revisions", ("report_id", "version"), None),
}


def test_fk_matrix_is_exact(mig: ModuleType) -> None:
    calls = run(mig, "upgrade")
    created = {(a[0], a[1], tuple(a[3]), a[2], tuple(a[4]), kw.get("ondelete"))
               for n, a, kw in calls if n == "create_foreign_key"}
    assert created == V6_FK_MATRIX
    dropped = [(n, a, kw) for n, a, kw in calls if n == "drop_constraint"]
    assert dropped == [("drop_constraint",
                        ("fk_claim_evidence_evidence_id_evidence", "claim_evidence"),
                        {"type_": "foreignkey"})]
    uniques = {(a[0], a[1], tuple(a[2])) for n, a, _ in calls if n == "create_unique_constraint"}
    assert uniques == {("uq_reports_id_job_id", "reports", ("id", "job_id")),
                       ("uq_report_revisions_id_report_id", "report_revisions",
                        ("id", "report_id")),
                       ("uq_research_claims_id_job_id", "research_claims", ("id", "job_id")),
                       ("uq_evidence_id_job_id", "evidence", ("id", "job_id")),
                       ("uq_agent_runs_job_id_execution_key", "agent_runs",
                        ("job_id", "execution_key"))}
    # the approved-revision FK targets the EXISTING 0001 unique; 0003 adds none for it
    assert ("report_revisions", ("report_id", "version")) not in {(t, c) for _, t, c in uniques}
    (initial,) = VERSIONS.glob("*_0001_*.py")
    assert ("sa.UniqueConstraint('report_id', 'version', "
            "name=op.f('uq_report_revisions_report_id_version'))"
            in initial.read_text(encoding="utf-8"))


def test_triggers_protect_exactly_the_required_columns(mig: ModuleType) -> None:
    assert set(mig.EVIDENCE_IMMUTABLE_COLUMNS) == {
        "id", "job_id", "task_id", "source_id", "passage", "passage_hash", "summary",
        "relevance_score", "ranking_score", "ranking_method", "evidence_type",
        "extraction_metadata"}
    assert set(mig.REVISION_IMMUTABLE_COLUMNS) == {"id", "report_id", "version", "content",
                                                   "markdown"}
    evidence_cols = {c.name for c in Base.metadata.tables["evidence"].columns}
    assert evidence_cols - set(mig.EVIDENCE_IMMUTABLE_COLUMNS) == {"created_at"}
    revision_cols = {c.name for c in Base.metadata.tables["report_revisions"].columns}
    assert revision_cols - set(mig.REVISION_IMMUTABLE_COLUMNS) == {
        "critic_review", "critic_score", "unresolved_issues", "created_at"}
    for sql, cols in ((mig.EVIDENCE_FUNCTION_SQL, mig.EVIDENCE_IMMUTABLE_COLUMNS),
                      (mig.REVISION_FUNCTION_SQL, mig.REVISION_IMMUTABLE_COLUMNS)):
        for c in cols:
            assert f"NEW.{c} IS DISTINCT FROM OLD.{c}" in sql
        assert "USING ERRCODE = 'restrict_violation'" in sql and "RETURN NEW" in sql
    assert "BEFORE UPDATE ON evidence FOR EACH ROW" in mig.EVIDENCE_TRIGGER_SQL
    assert "BEFORE UPDATE ON report_revisions FOR EACH ROW" in mig.REVISION_TRIGGER_SQL


def test_downgrade_reverses_everything(mig: ModuleType) -> None:
    up, down = run(mig, "upgrade"), run(mig, "downgrade")
    created_constraints = {a[0] for n, a, _ in up
                           if n in ("create_unique_constraint", "create_foreign_key",
                                    "create_check_constraint")}
    dropped_constraints = {a[0] for n, a, _ in down if n == "drop_constraint"}
    assert dropped_constraints == created_constraints
    assert {a[0] for n, a, _ in up if n == "create_index"} == {
        a[0] for n, a, _ in down if n == "drop_index"}
    assert {(a[0], a[1].name) for n, a, _ in up if n == "add_column"} == {
        (a[0], a[1]) for n, a, _ in down if n == "drop_column"}
    recreated = [(a, kw) for n, a, kw in down if n == "create_foreign_key"]
    assert recreated == [(("fk_claim_evidence_evidence_id_evidence", "claim_evidence",
                           "evidence", ["evidence_id"], ["id"]), {"ondelete": "CASCADE"})]
    drops = [norm(a[0]) for n, a, _ in down if n == "execute"]
    assert drops == ["DROP TRIGGER report_revisions_content_immutable ON report_revisions",
                     "DROP FUNCTION pl_report_revisions_content_immutable()",
                     "DROP TRIGGER evidence_immutable ON evidence",
                     "DROP FUNCTION pl_evidence_immutable()"]
    names = [n for n, _, _ in down]
    # FKs go before the uniques they depend on; every unique/check naming a new column goes
    # BEFORE that column (dropping a column silently drops constraints on it)
    last_fk_drop = max(i for i, (n, a, kw) in enumerate(down)
                       if n == "drop_constraint" and kw.get("type_") == "foreignkey")
    uq_drops = [i for i, (n, a, kw) in enumerate(down)
                if n == "drop_constraint" and kw.get("type_") in ("unique", "check")]
    parent_uq_drops = [i for i in uq_drops if down[i][2]["type_"] == "unique"
                       and down[i][1][0] != "uq_agent_runs_job_id_execution_key"]
    assert last_fk_drop < min(parent_uq_drops)
    assert max(uq_drops) < names.index("drop_column")


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_renders_as_postgresql_sql_offline(mig: ModuleType, direction: str) -> None:
    """Alembic offline (--sql) mode with the PostgreSQL dialect: no connection, no URL."""
    buf = io.StringIO()
    ctx = MigrationContext.configure(dialect_name="postgresql",
                                     opts={"as_sql": True, "output_buffer": buf})
    original = mig.op
    mig.op = Operations(ctx)
    try:
        getattr(mig, direction)()
    finally:
        mig.op = original
    sql = norm(buf.getvalue())
    if direction == "upgrade":
        assert sql.startswith(norm(mig.LOCK_SQL))
        assert ("ALTER TABLE claim_evidence ADD CONSTRAINT fk_claim_evidence_evidence_job "
                "FOREIGN KEY(evidence_id, job_id) REFERENCES evidence (id, job_id) "
                "DEFERRABLE INITIALLY DEFERRED;") in sql
        assert ("ALTER TABLE research_claims ADD CONSTRAINT fk_research_claims_report_job "
                "FOREIGN KEY(report_id, job_id) REFERENCES reports (id, job_id) "
                "ON DELETE CASCADE;") in sql
        assert ("ALTER TABLE reports ADD CONSTRAINT fk_reports_approved_revision FOREIGN "
                "KEY(id, approved_version) REFERENCES report_revisions (report_id, version);"
                ) in sql
        assert "ALTER TABLE claim_evidence DROP CONSTRAINT fk_claim_evidence_evidence_id_evidence" \
            in sql
        assert "ALTER TABLE research_claims ALTER COLUMN job_id SET NOT NULL" in sql
        assert "CREATE TRIGGER evidence_immutable BEFORE UPDATE ON evidence" in sql
    else:
        assert ("ALTER TABLE claim_evidence ADD CONSTRAINT fk_claim_evidence_evidence_id_evidence "
                "FOREIGN KEY(evidence_id) REFERENCES evidence (id) ON DELETE CASCADE;") in sql
        assert "ALTER TABLE agent_runs DROP COLUMN execution_key" in sql


# ---------------------------------------------------------------- models mirror migration


def _fks(table: str) -> dict[str, sa.ForeignKeyConstraint]:
    return {c.name: c for c in Base.metadata.tables[table].constraints
            if isinstance(c, sa.ForeignKeyConstraint)}


def test_models_mirror_the_fk_matrix(mig: ModuleType) -> None:
    for name, child, child_cols, parent, parent_cols, ondelete in V6_FK_MATRIX:
        fk = _fks(child)[name]
        assert tuple(fk.column_keys) == child_cols
        assert fk.referred_table.name == parent
        assert tuple(e.column.name for e in fk.elements) == parent_cols
        assert fk.ondelete == ondelete
    assert _fks("reports")["fk_reports_approved_revision"].use_alter
    # only the citation FK is deferred (a whole-job delete must cascade; see migration)
    deferred = {n for t in ("research_claims", "claim_evidence", "reports")
                for n, fk in _fks(t).items() if fk.deferrable}
    assert deferred == {"fk_claim_evidence_evidence_job"} == set(mig.DEFERRED_FKS)
    assert _fks("claim_evidence")["fk_claim_evidence_evidence_job"].initially == "DEFERRED"
    kws = {a[0]: kw for n, a, kw in run(mig, "upgrade") if n == "create_foreign_key"}
    assert kws["fk_claim_evidence_evidence_job"] == {"ondelete": None, "deferrable": True,
                                                     "initially": "DEFERRED"}
    assert all("deferrable" not in kw for name, kw in kws.items()
               if name != "fk_claim_evidence_evidence_job")
    assert "fk_claim_evidence_evidence_id_evidence" not in _fks("claim_evidence")
    assert {fk[0] for fk in mig.COMPOSITE_FKS} == {m[0] for m in V6_FK_MATRIX}


def test_models_mirror_columns_uniques_indexes_and_checks(mig: ModuleType) -> None:
    t = Base.metadata.tables
    assert t["research_claims"].c.job_id.nullable is False
    assert t["claim_evidence"].c.job_id.nullable is False
    assert t["reports"].c.approved_version.nullable is True
    for col in ("execution_key", "lease_token", "lease_expires_at"):
        assert t["agent_runs"].c[col].nullable is True
    assert t["agent_runs"].c.execution_key.type.length == 200
    uniques = {c.name for name in ("reports", "report_revisions", "research_claims",
                                   "evidence", "agent_runs")
               for c in t[name].constraints if isinstance(c, sa.UniqueConstraint)}
    for _, a, _ in [c for c in run(mig, "upgrade") if c[0] == "create_unique_constraint"]:
        assert a[0] in uniques
    assert "uq_report_revisions_report_id_version" in uniques          # 0001, the FK target
    indexes = {i.name for name in ("claim_evidence", "research_claims") for i in t[name].indexes}
    assert {"ix_claim_evidence_evidence_id_job_id", "ix_research_claims_job_id"} <= indexes
    checks = {c.name: str(c.sqltext) for name in ("reports", "agent_runs")
              for c in t[name].constraints if isinstance(c, sa.CheckConstraint)}
    assert norm(checks["ck_reports_approved_version_valid"]) == norm(mig.APPROVED_VERSION_CHECK)
    assert norm(checks["ck_agent_runs_lease_pair"]) == norm(mig.LEASE_PAIR_CHECK)
