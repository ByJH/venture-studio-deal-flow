"""add vertical column to deals

Revision ID: 2f3d9a5b4c1e
Revises: f78796d80d7a
Create Date: 2026-04-06 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "2f3d9a5b4c1e"
down_revision: Union[str, None] = "f78796d80d7a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("deals", sa.Column("vertical", sa.String(length=64), nullable=True))


def downgrade() -> None:
    op.drop_column("deals", "vertical")
