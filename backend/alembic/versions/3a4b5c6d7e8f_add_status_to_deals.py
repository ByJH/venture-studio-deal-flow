"""add status column to deals

Revision ID: 3a4b5c6d7e8f
Revises: 2f3d9a5b4c1e
Create Date: 2026-04-06 12:00:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "3a4b5c6d7e8f"
down_revision: Union[str, None] = "2f3d9a5b4c1e"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "deals",
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default="new",
        ),
    )


def downgrade() -> None:
    op.drop_column("deals", "status")
