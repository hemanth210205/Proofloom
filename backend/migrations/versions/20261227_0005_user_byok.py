"""user byok: encrypted gemini api key and preferred chat model on users

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-27
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("users", sa.Column("gemini_api_key_encrypted", sa.Text(), nullable=True))
    op.add_column("users", sa.Column("llm_chat_model", sa.String(length=120), nullable=True))


def downgrade() -> None:
    op.drop_column("users", "llm_chat_model")
    op.drop_column("users", "gemini_api_key_encrypted")
