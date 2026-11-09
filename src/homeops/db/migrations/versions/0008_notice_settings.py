"""notice settings: a quiet window and the proactive messages a household turned off

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-09 10:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "households",
        sa.Column("quiet_from", sa.SmallInteger(), server_default="22", nullable=False),
    )
    op.add_column(
        "households",
        sa.Column("quiet_until", sa.SmallInteger(), server_default="8", nullable=False),
    )
    op.add_column(
        "households",
        sa.Column(
            "muted", postgresql.ARRAY(sa.String(length=50)), server_default="{}", nullable=False
        ),
    )


def downgrade() -> None:
    op.drop_column("households", "muted")
    op.drop_column("households", "quiet_until")
    op.drop_column("households", "quiet_from")
