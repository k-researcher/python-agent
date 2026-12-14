"""Project permission rules and the decision bound to a queued action."""

import sqlalchemy as sa
from alembic import op

revision = "0027"
down_revision = "0026"


def upgrade() -> None:
    op.add_column("projects", sa.Column("autonomy", sa.JSON(), nullable=True))
    op.add_column("tool_calls", sa.Column("policy_stamp", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("tool_calls", "policy_stamp")
    op.drop_column("projects", "autonomy")
