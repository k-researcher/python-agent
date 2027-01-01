"""Ограниченная история результатов инструментов текущего запуска."""

import sqlalchemy as sa
from alembic import op

revision = "0030"
down_revision = "0029"


def upgrade() -> None:
    op.add_column("sessions", sa.Column("tool_progress", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("sessions", "tool_progress")
