import os
from functools import cache

import httpx
import psycopg
import pytest
from sqlalchemy import make_url

from homeops.config import get_settings

# No Langfuse traces from tests: with the keys in .env but no Langfuse server, the export
# fails at exit and prints a «Logging error» after the results. Real env vars beat .env.
os.environ["LANGFUSE_PUBLIC_KEY"] = os.environ["LANGFUSE_SECRET_KEY"] = ""


@cache
def _llm_server_up() -> bool:
    try:
        httpx.get(f"{get_settings().llm_base_url}/models", timeout=2).raise_for_status()
    except httpx.HTTPError:
        return False
    return True


@cache
def _postgres_up() -> bool:
    url = make_url(get_settings().database_url)
    try:
        psycopg.connect(
            host=url.host,
            port=url.port,
            user=url.username,
            password=url.password,
            dbname=url.database,
            connect_timeout=2,
        ).close()
    except psycopg.OperationalError:
        return False
    return True


_SERVICES = {
    "llm": (_llm_server_up, "local model server (Ollama) not reachable"),
    "db": (_postgres_up, "Postgres not reachable (docker compose up -d)"),
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for marker, (is_up, reason) in _SERVICES.items():
        marked = [item for item in items if item.get_closest_marker(marker)]
        if marked and not is_up():
            for item in marked:
                item.add_marker(pytest.mark.skip(reason=reason))
