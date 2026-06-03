from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text

from axentra.config import Settings


@pytest.mark.integration
def test_migration_0002_widens_vector_and_adds_family_column(db_url: str) -> None:
    """Apply 0001 then 0002; assert the new dim + column exist and round-trip."""
    from alembic import command
    from alembic.config import Config

    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "0002_phase2")

    dim = Settings().real_embedding_dim
    engine = create_engine(db_url)
    try:
        with engine.begin() as conn:
            # study.biomarker_family column exists and is nullable.
            col = conn.execute(
                text(
                    "SELECT data_type, is_nullable FROM information_schema.columns "
                    "WHERE table_name = 'study' AND column_name = 'biomarker_family'"
                )
            ).one()
            assert col.data_type == "character varying"
            assert col.is_nullable == "YES"

            # comparator_vectors.embedding now accepts a real-dim vector.
            literal = "[" + ",".join("0.0" for _ in range(dim)) + "]"
            conn.execute(
                text(
                    "INSERT INTO comparator_vectors "
                    "(nct_id, version, embedding, payload) "
                    "VALUES ('NCT1', '1', CAST(:v AS vector), CAST('{}' AS JSONB))"
                ),
                {"v": literal},
            )
            n = conn.execute(text("SELECT count(*) FROM comparator_vectors")).scalar_one()
            assert n == 1
    finally:
        engine.dispose()
