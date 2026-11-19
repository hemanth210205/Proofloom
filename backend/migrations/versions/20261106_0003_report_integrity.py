"""report integrity: claim ownership, cited-evidence protection, approved revision, leases

Plan v6 §7, written by hand in the reviewed order:

1. lock the affected tables (no concurrent writes between backfill and constraints);
2. the new nullable columns, then the parent uniques (one of which uses a new column);
3.-6. backfill ``research_claims.job_id`` and ``claim_evidence.job_id``, each followed by a
   validation block that aborts the WHOLE (transactional) migration with counts only;
7. ``job_id`` NOT NULL;
8. composite FKs, replacement of the CASCADE ``claim_evidence → evidence`` FK by the NO ACTION
   composite one, indexes, CHECKs, the ``agent_runs`` execution unique and the immutability
   triggers.

Nothing is guessed or deleted: inconsistent data aborts with a count and is fixed by hand.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-06
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# ---------------------------------------------------------------------------------- SQL

LOCK_SQL = ("LOCK TABLE reports, report_revisions, research_claims, claim_evidence, evidence "
            "IN SHARE ROW EXCLUSIVE MODE")

BACKFILL_CLAIMS_SQL = """
UPDATE research_claims rc SET job_id = r.job_id
FROM reports r WHERE r.id = rc.report_id
"""

VALIDATE_CLAIMS_SQL = """
DO $$
DECLARE n bigint;
BEGIN
  SELECT count(*) INTO n FROM research_claims rc
    LEFT JOIN reports r ON r.id = rc.report_id WHERE r.id IS NULL;
  IF n > 0 THEN RAISE EXCEPTION '0003: % research_claims without a report', n; END IF;
  SELECT count(*) INTO n FROM research_claims WHERE job_id IS NULL;
  IF n > 0 THEN RAISE EXCEPTION '0003: % research_claims not backfilled', n; END IF;
  SELECT count(*) INTO n FROM research_claims rc
    LEFT JOIN report_revisions rv ON rv.id = rc.revision_id WHERE rv.id IS NULL;
  IF n > 0 THEN RAISE EXCEPTION '0003: % research_claims without a revision', n; END IF;
  SELECT count(*) INTO n FROM research_claims rc
    JOIN report_revisions rv ON rv.id = rc.revision_id WHERE rv.report_id <> rc.report_id;
  IF n > 0 THEN RAISE EXCEPTION '0003: % claims whose revision belongs to another report', n;
  END IF;
END $$;
"""

BACKFILL_CITATIONS_SQL = """
UPDATE claim_evidence ce SET job_id = rc.job_id
FROM research_claims rc WHERE rc.id = ce.claim_id
"""

VALIDATE_CITATIONS_SQL = """
DO $$
DECLARE n bigint;
BEGIN
  SELECT count(*) INTO n FROM claim_evidence ce
    LEFT JOIN research_claims rc ON rc.id = ce.claim_id WHERE rc.id IS NULL;
  IF n > 0 THEN RAISE EXCEPTION '0003: % claim_evidence rows without a claim', n; END IF;
  SELECT count(*) INTO n FROM claim_evidence WHERE job_id IS NULL;
  IF n > 0 THEN RAISE EXCEPTION '0003: % claim_evidence rows not backfilled', n; END IF;
  SELECT count(*) INTO n FROM claim_evidence ce
    LEFT JOIN evidence e ON e.id = ce.evidence_id WHERE e.id IS NULL;
  IF n > 0 THEN RAISE EXCEPTION '0003: % claim_evidence rows without evidence', n; END IF;
  SELECT count(*) INTO n FROM claim_evidence ce
    JOIN evidence e ON e.id = ce.evidence_id WHERE e.job_id <> ce.job_id;
  IF n > 0 THEN RAISE EXCEPTION '0003: % cross-job evidence citations', n; END IF;
END $$;
"""

# Evidence is immutable: content, linkage and score columns.
EVIDENCE_IMMUTABLE_COLUMNS = (
    "id", "job_id", "task_id", "source_id", "passage", "passage_hash", "summary",
    "relevance_score", "ranking_score", "ranking_method", "evidence_type", "extraction_metadata",
)
# Revision content is immutable; critic_review / critic_score / unresolved_issues stay writable.
REVISION_IMMUTABLE_COLUMNS = ("id", "report_id", "version", "content", "markdown")


def _immutable_function_sql(function: str, message: str, columns: Sequence[str]) -> str:
    changed = "\n     OR ".join(f"NEW.{c} IS DISTINCT FROM OLD.{c}" for c in columns)
    return f"""
CREATE FUNCTION {function}() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF {changed} THEN
    RAISE EXCEPTION '{message}' USING ERRCODE = 'restrict_violation';
  END IF;
  RETURN NEW;
END $$;
"""


EVIDENCE_FUNCTION = "pl_evidence_immutable"
REVISION_FUNCTION = "pl_report_revisions_content_immutable"
EVIDENCE_TRIGGER = "evidence_immutable"
REVISION_TRIGGER = "report_revisions_content_immutable"

EVIDENCE_FUNCTION_SQL = _immutable_function_sql(EVIDENCE_FUNCTION, "evidence_immutable",
                                                EVIDENCE_IMMUTABLE_COLUMNS)
REVISION_FUNCTION_SQL = _immutable_function_sql(REVISION_FUNCTION,
                                                "report_revision_content_immutable",
                                                REVISION_IMMUTABLE_COLUMNS)
EVIDENCE_TRIGGER_SQL = (f"CREATE TRIGGER {EVIDENCE_TRIGGER} BEFORE UPDATE ON evidence "
                        f"FOR EACH ROW EXECUTE FUNCTION {EVIDENCE_FUNCTION}()")
REVISION_TRIGGER_SQL = (f"CREATE TRIGGER {REVISION_TRIGGER} BEFORE UPDATE ON report_revisions "
                        f"FOR EACH ROW EXECUTE FUNCTION {REVISION_FUNCTION}()")

APPROVED_VERSION_CHECK = ("approved_version IS NULL OR "
                          "(approved_version >= 1 AND approved_version <= current_version)")
LEASE_PAIR_CHECK = "(lease_token IS NULL) = (lease_expires_at IS NULL)"

# (name, child table, child columns, parent table, parent columns, ondelete) — v6 §7 matrix.
COMPOSITE_FKS: tuple[tuple[str, str, list[str], str, list[str], str | None], ...] = (
    ("fk_research_claims_report_job", "research_claims", ["report_id", "job_id"],
     "reports", ["id", "job_id"], "CASCADE"),
    ("fk_research_claims_revision_report", "research_claims", ["revision_id", "report_id"],
     "report_revisions", ["id", "report_id"], "CASCADE"),
    ("fk_claim_evidence_claim_job", "claim_evidence", ["claim_id", "job_id"],
     "research_claims", ["id", "job_id"], "CASCADE"),
    ("fk_claim_evidence_evidence_job", "claim_evidence", ["evidence_id", "job_id"],
     "evidence", ["id", "job_id"], None),
    ("fk_reports_approved_revision", "reports", ["id", "approved_version"],
     "report_revisions", ["report_id", "version"], None),
)

# (name, table, columns)
PARENT_UNIQUES = (
    ("uq_reports_id_job_id", "reports", ["id", "job_id"]),
    ("uq_report_revisions_id_report_id", "report_revisions", ["id", "report_id"]),
    ("uq_research_claims_id_job_id", "research_claims", ["id", "job_id"]),
    ("uq_evidence_id_job_id", "evidence", ["id", "job_id"]),
)

OLD_EVIDENCE_FK = "fk_claim_evidence_evidence_id_evidence"

# Checked at COMMIT. PostgreSQL executes each nested cascade as its own statement: deleting a
# job cascades to evidence (job → evidence) in a separate statement from job → reports →
# research_claims → claim_evidence, so an immediate NO ACTION check fires while the citations
# still exist and a job could never be deleted. Deferred, cited evidence still cannot be
# deleted (the commit fails) and a whole-job delete passes.
DEFERRED_FKS = frozenset({"fk_claim_evidence_evidence_job"})


# ---------------------------------------------------------------------------------- upgrade


def upgrade() -> None:
    # 1. no concurrent writes between backfill and constraints
    op.execute(LOCK_SQL)

    # 2. new nullable columns, then the parent uniques (uq_research_claims_id_job_id needs the
    #    new research_claims.job_id column)
    op.add_column("research_claims", sa.Column("job_id", sa.Uuid(), nullable=True))
    op.add_column("claim_evidence", sa.Column("job_id", sa.Uuid(), nullable=True))
    op.add_column("reports", sa.Column("approved_version", sa.Integer(), nullable=True))
    op.add_column("agent_runs", sa.Column("execution_key", sa.String(length=200),
                                          nullable=True))
    op.add_column("agent_runs", sa.Column("lease_token", sa.Uuid(), nullable=True))
    op.add_column("agent_runs", sa.Column("lease_expires_at", sa.DateTime(timezone=True),
                                          nullable=True))
    for name, table, columns in PARENT_UNIQUES:
        op.create_unique_constraint(op.f(name), table, columns)

    # 3.-6. backfill + validation (RAISE aborts the whole transactional migration)
    op.execute(BACKFILL_CLAIMS_SQL)
    op.execute(VALIDATE_CLAIMS_SQL)
    op.execute(BACKFILL_CITATIONS_SQL)
    op.execute(VALIDATE_CITATIONS_SQL)

    # 7. NOT NULL
    op.alter_column("research_claims", "job_id", existing_type=sa.Uuid(), nullable=False)
    op.alter_column("claim_evidence", "job_id", existing_type=sa.Uuid(), nullable=False)

    # 8. composite FKs, the replaced FK, indexes, CHECKs, execution unique, triggers
    for name, child, child_cols, parent, parent_cols, ondelete in COMPOSITE_FKS:
        deferred = ({"deferrable": True, "initially": "DEFERRED"} if name in DEFERRED_FKS
                    else {})
        op.create_foreign_key(op.f(name), child, parent, child_cols, parent_cols,
                              ondelete=ondelete, **deferred)
    op.drop_constraint(op.f(OLD_EVIDENCE_FK), "claim_evidence", type_="foreignkey")
    op.create_index(op.f("ix_claim_evidence_evidence_id_job_id"), "claim_evidence",
                    ["evidence_id", "job_id"], unique=False)
    op.create_index(op.f("ix_research_claims_job_id"), "research_claims", ["job_id"],
                    unique=False)
    op.create_check_constraint(op.f("ck_reports_approved_version_valid"), "reports",
                               APPROVED_VERSION_CHECK)
    op.create_unique_constraint(op.f("uq_agent_runs_job_id_execution_key"), "agent_runs",
                                ["job_id", "execution_key"])
    op.create_check_constraint(op.f("ck_agent_runs_lease_pair"), "agent_runs",
                               LEASE_PAIR_CHECK)
    op.execute(EVIDENCE_FUNCTION_SQL)
    op.execute(EVIDENCE_TRIGGER_SQL)
    op.execute(REVISION_FUNCTION_SQL)
    op.execute(REVISION_TRIGGER_SQL)


# ---------------------------------------------------------------------------------- downgrade


def downgrade() -> None:
    op.execute(f"DROP TRIGGER {REVISION_TRIGGER} ON report_revisions")
    op.execute(f"DROP FUNCTION {REVISION_FUNCTION}()")
    op.execute(f"DROP TRIGGER {EVIDENCE_TRIGGER} ON evidence")
    op.execute(f"DROP FUNCTION {EVIDENCE_FUNCTION}()")
    op.drop_constraint(op.f("ck_agent_runs_lease_pair"), "agent_runs", type_="check")
    op.drop_constraint(op.f("uq_agent_runs_job_id_execution_key"), "agent_runs",
                       type_="unique")
    op.drop_constraint(op.f("ck_reports_approved_version_valid"), "reports", type_="check")
    op.drop_index(op.f("ix_research_claims_job_id"), table_name="research_claims")
    op.drop_index(op.f("ix_claim_evidence_evidence_id_job_id"), table_name="claim_evidence")
    for name, child, *_ in reversed(COMPOSITE_FKS):
        op.drop_constraint(op.f(name), child, type_="foreignkey")
    op.create_foreign_key(op.f(OLD_EVIDENCE_FK), "claim_evidence", "evidence",
                          ["evidence_id"], ["id"], ondelete="CASCADE")
    # uniques BEFORE the columns: dropping research_claims.job_id would drop its unique too
    for name, table, _ in reversed(PARENT_UNIQUES):
        op.drop_constraint(op.f(name), table, type_="unique")
    op.drop_column("agent_runs", "lease_expires_at")
    op.drop_column("agent_runs", "lease_token")
    op.drop_column("agent_runs", "execution_key")
    op.drop_column("reports", "approved_version")
    op.drop_column("claim_evidence", "job_id")
    op.drop_column("research_claims", "job_id")
