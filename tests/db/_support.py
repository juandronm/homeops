"""Helpers shared by the database tests."""

from pathlib import Path

from alembic.config import Config
from sqlalchemy import URL, create_engine, make_url, text

from homeops.config import get_settings

ROOT = Path(__file__).parents[2]


def scratch_db_url(suffix: str = "test") -> URL:
    """URL of `<dev db>_<suffix>` on the dev server, so tests never touch dev data."""
    dev_url = make_url(get_settings().database_url)
    return dev_url.set(database=f"{dev_url.database}_{suffix}")


def recreate_database(url: URL) -> None:
    admin = create_engine(get_settings().database_url, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    admin.dispose()


def alembic_config(url: URL) -> Config:
    config = Config(ROOT / "alembic.ini")
    # ConfigParser treats "%" as interpolation, so escape it (e.g. in passwords)
    config.set_main_option(
        "sqlalchemy.url", url.render_as_string(hide_password=False).replace("%", "%%")
    )
    return config
