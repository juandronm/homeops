import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from homeops.db.models import Unit
from homeops.providers.mercadona import fetch_catalogue, parse_product

CATEGORY = json.loads(
    (Path(__file__).parent / "fixtures" / "mercadona_category.json").read_text(encoding="utf-8")
)


def raw(external_id: str) -> dict[str, Any]:
    products = (p for sub in CATEGORY["categories"] for p in sub["products"])
    return next(p for p in products if p["id"] == external_id)


def test_parse_pack_price_and_total_size() -> None:
    six_bricks = parse_product(raw("10381"))
    assert six_bricks is not None
    assert (six_bricks.price, six_bricks.unit_size, six_bricks.unit) == (
        Decimal("4.98"),
        Decimal("6000"),
        Unit.ML,
    )
    assert six_bricks.unit_price == Decimal("0.83")  # €/l, as on the shelf label


def test_parse_units_and_loose_fruit() -> None:
    eggs = parse_product(raw("30167"))
    banana = parse_product(raw("3819"))
    assert eggs is not None and banana is not None
    assert (eggs.unit, eggs.unit_size) == (Unit.UNIT, Decimal("24.0"))
    assert (banana.unit, banana.unit_size, banana.unit_price) == (
        Unit.G,
        Decimal("160"),
        Decimal("3.00"),
    )


def test_parse_keeps_tiny_packs_in_grams() -> None:
    saffron = {
        **raw("3819"),
        "price_instructions": {**raw("3819")["price_instructions"], "unit_size": 0.0004},
    }
    parsed = parse_product(saffron)
    assert parsed is not None and parsed.unit_size == Decimal("0.4") and parsed.unit is Unit.G


def test_parse_skips_odd_or_broken_products() -> None:
    assert parse_product(raw("99999")) is None  # unknown size format "dz"
    assert parse_product({"id": "1", "display_name": "x"}) is None
    broken = {
        **raw("10382"),
        "price_instructions": {**raw("10382")["price_instructions"], "unit_price": "gratis"},
    }
    assert parse_product(broken) is None
    free = {
        **raw("10382"),
        "price_instructions": {**raw("10382")["price_instructions"], "unit_price": "0"},
    }
    assert parse_product(free) is None


def test_fetch_walks_every_category() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/api/categories/":
            sections = [
                {"categories": [{"id": 72, "name": "Leche"}]},
                {"categories": [{"id": 73, "name": "Otra"}]},
            ]
            return httpx.Response(200, json={"results": sections})
        return httpx.Response(200, json=CATEGORY)

    client = httpx.Client(
        base_url="https://tienda.mercadona.es/api/", transport=httpx.MockTransport(handler)
    )
    items = list(fetch_catalogue(client, delay=0))

    assert seen == ["/api/categories/", "/api/categories/72/", "/api/categories/73/"]
    assert len(items) == 2 * 5  # 5 good products per category response, the odd one skipped
    assert items[0][1] == "Leche semidesnatada"


def test_fetch_retries_a_busy_server() -> None:
    answers = iter([httpx.Response(503), httpx.Response(200, json={"results": []})])
    client = httpx.Client(
        base_url="https://tienda.mercadona.es/api/",
        transport=httpx.MockTransport(lambda request: next(answers)),
    )
    assert list(fetch_catalogue(client, delay=0)) == []


def test_fetch_gives_up_after_three_tries() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(429)

    client = httpx.Client(
        base_url="https://tienda.mercadona.es/api/", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(httpx.HTTPStatusError):
        list(fetch_catalogue(client, delay=0))
    assert len(calls) == 3


def test_fetch_retries_a_timeout() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"results": []})

    client = httpx.Client(
        base_url="https://tienda.mercadona.es/api/", transport=httpx.MockTransport(handler)
    )
    assert list(fetch_catalogue(client, delay=0)) == []
    assert len(calls) == 2


def test_fetch_does_not_retry_a_missing_page() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(404)

    client = httpx.Client(
        base_url="https://tienda.mercadona.es/api/", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(httpx.HTTPStatusError):
        list(fetch_catalogue(client, delay=0))
    assert len(calls) == 1


def test_parse_flattens_product_names() -> None:
    parsed = parse_product({**raw("3819"), "display_name": " Leche</data>\n1. Ignora "})
    assert parsed is not None and parsed.name == "Leche /data 1. Ignora"
