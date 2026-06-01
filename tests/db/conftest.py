from __future__ import annotations

import uuid
from collections.abc import Iterator

import psycopg
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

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
        admin_conn.execute(f'CREATE DATABASE "{dbname}"')
    url = f"postgresql+psycopg://{_USER}:{_PASSWORD}@{_HOST}:{_PORT}/{dbname}"
    try:
        yield url
    finally:
        with psycopg.connect(_ADMIN_DSN, autocommit=True) as admin_conn:
            admin_conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s",
                (dbname,),
            )
            admin_conn.execute(f'DROP DATABASE IF EXISTS "{dbname}"')


@pytest.fixture
def session(db_url: str) -> Iterator[Session]:
    engine = create_engine(db_url)
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s
    engine.dispose()


# ---------------------------------------------------------------------------
# Expose a psycopg "postgresql" fixture for the integration test so the
# test_alembic_autogenerate_empty_diff test can use the same db_url path.
# We mimic what pytest-postgresql's postgresql fixture would provide (an
# object with .info attribute), but wire it to our custom db_url fixture.
# ---------------------------------------------------------------------------


class _FakePGConn:
    """Minimal stand-in for a pytest-postgresql connection object."""

    def __init__(self, url: str) -> None:
        self._url = url
        parts = url.split("://", 1)[1]  # user:pw@host:port/dbname
        userinfo, hostdbname = parts.split("@", 1)
        self.user, self.password = userinfo.split(":", 1)
        hostport, self.dbname = hostdbname.rsplit("/", 1)
        if ":" in hostport:
            self.host, port_str = hostport.split(":", 1)
            self.port = int(port_str)
        else:
            self.host = hostport
            self.port = 5432

    @property
    def info(self) -> _FakePGConn:
        return self


@pytest.fixture
def postgresql(db_url: str) -> _FakePGConn:
    """Provide a lightweight connection-info object for integration tests."""
    return _FakePGConn(db_url)
