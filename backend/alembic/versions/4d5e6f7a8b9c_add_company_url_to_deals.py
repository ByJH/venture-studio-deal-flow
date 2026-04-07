"""add company_url column to deals

Revision ID: 4d5e6f7a8b9c
Revises: 3a4b5c6d7e8f
Create Date: 2026-04-06 13:10:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "4d5e6f7a8b9c"
down_revision: Union[str, None] = "3a4b5c6d7e8f"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("deals", sa.Column("company_url", sa.String(length=255), nullable=True))


def downgrade() -> None:
    op.drop_column("deals", "company_url")
