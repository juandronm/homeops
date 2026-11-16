import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import URL, create_engine, inspect

from homeops.db import Base
from tests.db._support import alembic_config, recreate_database, scratch_db_url

pytestmark = pytest.mark.db

TABLES = {
    "households",
    "members",
    "products",
    "pantry_items",
    "meal_plans",
    "price_snapshots",
    "carts",
    "expenses",
    "budgets",
    "chores",
}


def test_migrations_match_models(db_url: URL) -> None:
    # Fails when a model changes without a matching migration
    engine = create_engine(db_url)
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    engine.dispose()

    assert diff == []


def test_downgrade_and_upgrade_round_trip() -> None:
    url = scratch_db_url("test_migrations")
    recreate_database(url)
    config = alembic_config(url)
    engine = create_engine(url)

    command.upgrade(config, "head")
    assert set(inspect(engine).get_table_names()) >= TABLES

    command.downgrade(config, "base")
    assert TABLES.isdisjoint(inspect(engine).get_table_names())

    command.upgrade(config, "head")
    assert set(inspect(engine).get_table_names()) >= TABLES
    engine.dispose()
