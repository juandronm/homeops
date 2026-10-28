"""Fixtures for tests against a real Postgres.

Each run recreates `<dev db>_test` from the Alembic migrations, and every
test rolls back its changes, even after `commit()`.
"""

from collections.abc import Iterator

import pytest
from alembic import command
from sqlalchemy import URL, create_engine
from sqlalchemy.orm import Session

from tests.db._support import alembic_config, recreate_database, scratch_db_url


@pytest.fixture(scope="session")
def db_url() -> URL:
    url = scratch_db_url()
    recreate_database(url)
    command.upgrade(alembic_config(url), "head")
    return url


@pytest.fixture
def session(db_url: URL) -> Iterator[Session]:
    engine = create_engine(db_url)
    with engine.connect() as conn:
        outer = conn.begin()
        with Session(conn, join_transaction_mode="create_savepoint") as s:
            yield s
        outer.rollback()
    engine.dispose()
