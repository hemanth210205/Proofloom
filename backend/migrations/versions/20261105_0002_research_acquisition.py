"""research acquisition: task_sources, stored page text, raw ranking scores, ownership chain

Adds the per-task candidate/source ledger (``task_sources``), extracted page text and fetch
metadata on ``sources``, raw ranking scores on ``evidence``, and a database-enforced ownership chain:

    research_tasks (UNIQUE id, job_id)
        ▲ (task_id, job_id)                     task_sources
        ▲ (task_id, job_id, source_id)          evidence

so an evidence row can only quote a source linked to its own task of its own job.
Written by hand in the reviewed order (Phase 3, Stage 1); verified by ``alembic check`` and the
migration roundtrip tests.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-05
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TASK_SOURCE_STATUSES = ("candidate", "fetched", "cached", "duplicate", "rejected", "failed")


def upgrade() -> None:
    # 1. sources: extracted text (bounded) + fetch metadata
    op.add_column("sources", sa.Column("content_text", sa.Text(), nullable=True))
    op.add_column(
        "sources",
        sa.Column("fetch_metadata", postgresql.JSONB(astext_type=sa.Text()),
                  server_default=sa.text("'{}'::jsonb"), nullable=False),
    )
    op.create_check_constraint(
        op.f("ck_sources_content_text_max_length"), "sources",
        "content_text IS NULL OR char_length(content_text) <= 500000",
    )

    # 2. evidence: raw ranking score + method
    op.add_column("evidence", sa.Column("ranking_score", sa.Float(), nullable=True))
    op.add_column("evidence", sa.Column("ranking_method", sa.String(length=32), nullable=True))

    # 3. research_tasks: (id, job_id) unique, target of the composite FKs below
    op.create_unique_constraint(
        op.f("uq_research_tasks_id_job_id"), "research_tasks", ["id", "job_id"]
    )

    # 4. task_sources
    op.create_table(
        "task_sources",
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("task_id", sa.Uuid(), nullable=False),
        sa.Column("source_id", sa.Uuid(), nullable=True),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("url_hash", sa.String(length=64), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=True),
        sa.Column("search_query", sa.Text(), nullable=True),
        sa.Column("search_rank", sa.Integer(), nullable=True),
        sa.Column(
            "status",
            sa.Enum(*_TASK_SOURCE_STATUSES, name="task_source_status", native_enum=False,
                    create_constraint=True, length=32),
            server_default="candidate", nullable=False,
        ),
        sa.Column("reason", sa.String(length=64), nullable=True),
        sa.Column("relevance_raw", sa.Float(), nullable=True),
        sa.Column("evidence_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"),
                  nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"),
                  nullable=False),
        sa.CheckConstraint("evidence_count >= 0",
                           name=op.f("ck_task_sources_evidence_count_non_negative")),
        sa.CheckConstraint("search_rank IS NULL OR search_rank >= 1",
                           name=op.f("ck_task_sources_search_rank_positive")),
        sa.CheckConstraint("status NOT IN ('fetched', 'cached') OR source_id IS NOT NULL",
                           name=op.f("ck_task_sources_fetched_requires_source")),
        sa.ForeignKeyConstraint(["job_id"], ["research_jobs.id"],
                                name=op.f("fk_task_sources_job_id_research_jobs"),
                                ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"],
                                name=op.f("fk_task_sources_source_id_sources"),
                                ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["task_id", "job_id"],
                                ["research_tasks.id", "research_tasks.job_id"],
                                name=op.f("fk_task_sources_task_id_research_tasks"),
                                ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_task_sources")),
        sa.UniqueConstraint("task_id", "job_id", "source_id",
                            name=op.f("uq_task_sources_task_id_job_id_source_id")),
        sa.UniqueConstraint("task_id", "url_hash", name=op.f("uq_task_sources_task_id_url_hash")),
    )
    op.create_index(op.f("ix_task_sources_job_id"), "task_sources", ["job_id"], unique=False)
    op.create_index(op.f("ix_task_sources_source_id"), "task_sources", ["source_id"],
                    unique=False)

    # 5. Backfill: link every source already quoted by evidence to that evidence's task, so the
    #    composite FK in step 7 validates on populated databases too.
    op.execute(
        """
        INSERT INTO task_sources (job_id, task_id, source_id, url, url_hash, status,
                                  evidence_count)
        SELECT e.job_id, e.task_id, e.source_id, s.url, s.url_hash, 'fetched', count(*)
        FROM evidence e JOIN sources s ON s.id = e.source_id
        GROUP BY e.job_id, e.task_id, e.source_id, s.url, s.url_hash
        ON CONFLICT DO NOTHING
        """
    )

    # 6./7. evidence: replace the plain task FK by the composite FK into task_sources
    op.drop_constraint(op.f("fk_evidence_task_id_research_tasks"), "evidence",
                       type_="foreignkey")
    op.create_foreign_key(
        op.f("fk_evidence_task_id_task_sources"), "evidence", "task_sources",
        ["task_id", "job_id", "source_id"], ["task_id", "job_id", "source_id"],
        ondelete="CASCADE",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("fk_evidence_task_id_task_sources"), "evidence",
                       type_="foreignkey")
    op.create_foreign_key(
        op.f("fk_evidence_task_id_research_tasks"), "evidence", "research_tasks",
        ["task_id"], ["id"], ondelete="CASCADE",
    )
    op.drop_index(op.f("ix_task_sources_source_id"), table_name="task_sources")
    op.drop_index(op.f("ix_task_sources_job_id"), table_name="task_sources")
    op.drop_table("task_sources")
    op.drop_constraint(op.f("uq_research_tasks_id_job_id"), "research_tasks", type_="unique")
    op.drop_column("evidence", "ranking_method")
    op.drop_column("evidence", "ranking_score")
    op.drop_constraint(op.f("ck_sources_content_text_max_length"), "sources", type_="check")
    op.drop_column("sources", "fetch_metadata")
    op.drop_column("sources", "content_text")
