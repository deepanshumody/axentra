from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from axentra.config import Settings


def make_engine(settings: Settings | None = None) -> Engine:
    s = settings or Settings()
    return create_engine(s.database_url, future=True)


def make_sessionmaker(settings: Settings | None = None) -> sessionmaker:  # type: ignore[type-arg]
    return sessionmaker(bind=make_engine(settings), future=True)
