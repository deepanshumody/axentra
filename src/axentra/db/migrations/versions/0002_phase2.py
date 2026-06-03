"""phase 2: widen comparator_vectors embedding + add study.biomarker_family

Revision ID: 0002_phase2
Revises: 0001_initial
Create Date: 2026-06-02 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from axentra.config import Settings

revision: str = "0002_phase2"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    dim = Settings().real_embedding_dim
    # Widen the pgvector column from vector(16) to vector(<real_embedding_dim>).
    # Existing rows (16-dim) would not fit; the corpus is rebuilt at the new dim,
    # so we drop-and-recreate the column rather than attempt an in-place cast.
    op.execute("ALTER TABLE comparator_vectors DROP COLUMN embedding")
    op.execute(f"ALTER TABLE comparator_vectors ADD COLUMN embedding vector({dim}) NOT NULL")

    op.add_column(
        "study",
        sa.Column("biomarker_family", sa.String(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("study", "biomarker_family")
    op.execute("ALTER TABLE comparator_vectors DROP COLUMN embedding")
    op.execute("ALTER TABLE comparator_vectors ADD COLUMN embedding vector(16) NOT NULL")
