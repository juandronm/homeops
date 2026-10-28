from functools import cache

import httpx
import pytest

from homeops.config import get_settings


@cache
def _llm_server_up() -> bool:
    try:
        httpx.get(f"{get_settings().llm_base_url}/models", timeout=2).raise_for_status()
    except httpx.HTTPError:
        return False
    return True


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    llm_items = [item for item in items if item.get_closest_marker("llm")]
    if llm_items and not _llm_server_up():
        skip = pytest.mark.skip(reason="local model server (Ollama) not reachable")
        for item in llm_items:
            item.add_marker(skip)
