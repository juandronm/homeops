"""expense categories: what each receipt cost per spending category

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-03 10:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "expenses",
        sa.Column(
            "by_category",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
    )
    # Receipts saved before this have no lines to split: all of it is «Otros»
    op.execute("UPDATE expenses SET by_category = jsonb_build_object('Otros', amount::text)")
    op.drop_column("expenses", "category")  # never filled: one receipt holds many categories


def downgrade() -> None:
    op.add_column("expenses", sa.Column("category", sa.String(length=50), nullable=True))
    op.drop_column("expenses", "by_category")
