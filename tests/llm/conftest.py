# Live-model tests that also need Postgres reuse the database fixtures
from tests.db.conftest import db_url, session

__all__ = ["db_url", "session"]
