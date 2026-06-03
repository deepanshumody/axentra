"""Shared pytest fixtures for the Axentra test suite.

Owns the throwaway-uuid test-database fixtures (``db_url``/``session``) plus the
lightweight ``postgresql`` connection-info stand-in. These are promoted to the
root so ``tests/db``, ``tests/corpus``, and future ``tests/evidence`` share one
implementation instead of duplicating the pattern per package.
"""

from __future__ import annotations

import urllib.parse
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from axentra.config import Settings
from axentra.db.models import Base

_ADMIN_DSN = "postgresql://axentra:axentra@localhost:5432/axentra"
_HOST = "localhost"
_PORT = 5432
_USER = "axentra"
_PASSWORD = "axentra"


@pytest.fixture
def db_url() -> Iterator[str]:
    """Create a fresh, isolated test database and drop it when done."""
    dbname = f"axentra_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(_ADMIN_DSN, autocommit=True) as admin_conn:
        admin_conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))
    url = f"postgresql+psycopg://{_USER}:{_PASSWORD}@{_HOST}:{_PORT}/{dbname}"
    try:
        yield url
    finally:
        with psycopg.connect(_ADMIN_DSN, autocommit=True) as admin_conn:
            admin_conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s",
                (dbname,),
            )
            admin_conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(dbname)))


@pytest.fixture
def session(db_url: str) -> Iterator[Session]:
    engine = create_engine(db_url)
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
        Base.metadata.create_all(engine)
        # comparator_vectors uses a hand-written vector(N) column that is not
        # represented in the ORM Base; create it explicitly to mirror the
        # 0001_initial + 0002_phase2 Alembic migrations so PgVectorStore
        # integration tests work at the configurable real_embedding_dim.
        _dim = Settings().real_embedding_dim
        with engine.begin() as conn:
            conn.exec_driver_sql(
                f"""
                CREATE TABLE IF NOT EXISTS comparator_vectors (
                    id SERIAL PRIMARY KEY,
                    nct_id VARCHAR NOT NULL,
                    version VARCHAR NOT NULL,
                    embedding vector({_dim}) NOT NULL,
                    payload JSONB NOT NULL,
                    tenant_id VARCHAR NOT NULL DEFAULT 'public',
                    consent_flag BOOLEAN NOT NULL DEFAULT false
                )
                """
            )
        with Session(engine) as s:
            yield s
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# Expose a psycopg "postgresql" fixture for integration tests so the
# test_alembic_autogenerate_empty_diff test can use the same db_url path.
# We mimic what pytest-postgresql's postgresql fixture would provide (an
# object with .info attribute), but wire it to our custom db_url fixture.
# ---------------------------------------------------------------------------


class _FakePGConn:
    """Minimal stand-in for a pytest-postgresql connection object."""

    def __init__(self, url: str) -> None:
        self._url = url
        parsed = urllib.parse.urlsplit(url)
        self.user = parsed.username or ""
        self.password = parsed.password or ""
        self.host = parsed.hostname or "localhost"
        self.port = parsed.port or 5432
        self.dbname = parsed.path.lstrip("/")

    @property
    def info(self) -> _FakePGConn:
        return self


@pytest.fixture
def postgresql(db_url: str) -> _FakePGConn:
    """Provide a lightweight connection-info object for integration tests."""
    return _FakePGConn(db_url)
