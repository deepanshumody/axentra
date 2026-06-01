"""initial schema

Revision ID: 0001_initial
Revises:
Create Date: 2026-06-01 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "provenance_record",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source_system", sa.String(), nullable=False),
        sa.Column("source_doc_id", sa.String(), nullable=False),
        sa.Column("source_version", sa.String(), nullable=True),
        sa.Column("passage_locator", sa.String(), nullable=True),
        sa.Column("extractor", sa.String(), nullable=False),
        sa.Column("extractor_version", sa.String(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("approval_status", sa.String(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("consent_flag", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "study",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("nct_id", sa.String(), nullable=False),
        sa.Column("sponsor_name", sa.String(), nullable=False),
        sa.Column("sponsor_class", sa.String(), nullable=False),
        sa.Column("indication_text", sa.String(), nullable=False),
        sa.Column("indication_mesh_id", sa.String(), nullable=True),
        sa.Column("therapeutic_area", sa.String(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("consent_flag", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("nct_id"),
    )

    op.create_table(
        "study_version",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("study_id", sa.Integer(), nullable=False),
        sa.Column("version_label", sa.String(), nullable=False),
        sa.Column("phase", sa.String(), nullable=False),
        sa.Column("design_date", sa.Date(), nullable=True),
        sa.Column("cto_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("provenance_id", sa.Integer(), nullable=False),
        sa.Column("valid_from", sa.Date(), nullable=True),
        sa.Column("valid_to", sa.Date(), nullable=True),
        sa.Column("system_from", sa.DateTime(), nullable=True),
        sa.Column("system_to", sa.DateTime(), nullable=True),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("consent_flag", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["study_id"], ["study.id"]),
        sa.ForeignKeyConstraint(["provenance_id"], ["provenance_record.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "study_amendment",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("study_id", sa.Integer(), nullable=False),
        sa.Column("nct_id", sa.String(), nullable=False),
        sa.Column("from_version", sa.String(), nullable=False),
        sa.Column("to_version", sa.String(), nullable=False),
        sa.Column("submitted_date", sa.Date(), nullable=False),
        sa.Column("changed_fields", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("category", sa.String(), nullable=False),
        sa.Column("is_substantial", sa.Boolean(), nullable=False),
        sa.Column("provenance_id", sa.Integer(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("consent_flag", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["study_id"], ["study.id"]),
        sa.ForeignKeyConstraint(["provenance_id"], ["provenance_record.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "eligibility_row",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("study_version_id", sa.Integer(), nullable=False),
        sa.Column("text", sa.String(), nullable=False),
        sa.Column("is_inclusion", sa.Boolean(), nullable=False),
        sa.Column("structured", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("provenance_id", sa.Integer(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("consent_flag", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["study_version_id"], ["study_version.id"]),
        sa.ForeignKeyConstraint(["provenance_id"], ["provenance_record.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "endpoint_row",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("study_version_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("is_primary", sa.Boolean(), nullable=False),
        sa.Column("provenance_id", sa.Integer(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("consent_flag", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["study_version_id"], ["study_version.id"]),
        sa.ForeignKeyConstraint(["provenance_id"], ["provenance_record.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "visit_row",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("study_version_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("day", sa.Integer(), nullable=False),
        sa.Column("window_days", sa.Integer(), nullable=False),
        sa.Column("provenance_id", sa.Integer(), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("consent_flag", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["study_version_id"], ["study_version.id"]),
        sa.ForeignKeyConstraint(["provenance_id"], ["provenance_record.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "evidence_row",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("flag_id", sa.String(), nullable=False),
        sa.Column("content_hash", sa.String(), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("tenant_id", sa.String(), nullable=False),
        sa.Column("consent_flag", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    # R9: comparator_vectors table read/written by PgVectorStore (Task 10).
    # The 'vector' type is hand-written (pgvector); excluded from autogenerate.
    op.execute(
        """
        CREATE TABLE comparator_vectors (
            id SERIAL PRIMARY KEY,
            nct_id VARCHAR NOT NULL,
            version VARCHAR NOT NULL,
            -- dimension must match Settings.embedding_dim (default 16)
            embedding vector(16) NOT NULL,
            payload JSONB NOT NULL,
            tenant_id VARCHAR NOT NULL DEFAULT 'public',
            consent_flag BOOLEAN NOT NULL DEFAULT false
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS comparator_vectors")
    op.drop_table("evidence_row")
    op.drop_table("visit_row")
    op.drop_table("endpoint_row")
    op.drop_table("eligibility_row")
    op.drop_table("study_amendment")
    op.drop_table("study_version")
    op.drop_table("study")
    op.drop_table("provenance_record")
