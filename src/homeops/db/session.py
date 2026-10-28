"""Engine and session factory.

Sync SQLAlchemy on purpose: psycopg's async mode does not run on Windows'
default event loop, and at household scale a thread per query is plenty.
Async callers (Telegram handlers) wrap calls in `asyncio.to_thread`.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from homeops.config import get_settings


@lru_cache
def get_engine() -> Engine:
    return create_engine(get_settings().database_url, pool_pre_ping=True)


@lru_cache
def _session_factory() -> sessionmaker[Session]:
    return sessionmaker(get_engine(), expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    """One unit of work: commits on success, rolls back on error."""
    with _session_factory().begin() as session:
        yield session
