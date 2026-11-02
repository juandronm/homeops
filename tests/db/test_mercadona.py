import zlib
from datetime import timedelta
from decimal import Decimal

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from homeops.db import EMBED_DIM, PriceSnapshot, Product, Unit
from homeops.providers import MercadonaProvider
from homeops.providers.base import StoreProduct
from homeops.providers.mercadona import embed_missing, sync_catalogue
from homeops.tools.matching import normalise

pytestmark = pytest.mark.db


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Shared words -> close vectors, so search can be tested without Ollama."""
    vectors = []
    for text in texts:
        vector = [0.0] * EMBED_DIM
        for word in normalise(text).split():
            vector[zlib.crc32(word.encode()) % EMBED_DIM] += 1.0
        vectors.append(vector)
    return vectors


def product(
    external_id: str, name: str, price: str, size: str, unit: Unit
) -> tuple[StoreProduct, str]:
    return StoreProduct(
        "mercadona", external_id, name, None, Decimal(price), Decimal(size), unit
    ), "x"


def milk(external_id: str, price: str, litres: str) -> tuple[StoreProduct, str]:
    return product(external_id, "Leche semidesnatada Hacendado", price, litres, Unit.L)


def embed_all(session: Session) -> None:
    while embed_missing(session, fake_embed, batch=2):
        pass


def provider(session: Session) -> MercadonaProvider:
    embed_all(session)
    return MercadonaProvider(session, fake_embed)


def test_sync_twice_keeps_one_product_and_adds_prices(session: Session) -> None:
    assert sync_catalogue(session, [milk("10382", "0.83", "1"), milk("10382", "0.83", "1")]) == 1
    sync_catalogue(session, [milk("10382", "0.89", "1")])

    count = select(func.count()).select_from(Product).where(Product.store == "mercadona")
    assert session.scalar(count) == 1
    prices = session.scalars(select(PriceSnapshot.price).order_by(PriceSnapshot.id)).all()
    assert prices == [Decimal("0.83"), Decimal("0.89")]


def test_search_uses_latest_price_cheapest_per_litre_first(session: Session) -> None:
    sync_catalogue(session, [milk("10381", "4.98", "6"), milk("10794", "1.64", "1.2")])
    sync_catalogue(session, [milk("10381", "6.00", "6"), milk("10794", "1.10", "1.2")])

    found = provider(session).search("leche")

    assert [(p.external_id, p.price) for p in found] == [
        ("10794", Decimal("1.10")),
        ("10381", Decimal("6.00")),
    ]
    assert found[0].unit_price == Decimal("0.92")


def test_products_missing_from_the_last_sync_are_not_found(session: Session) -> None:
    sync_catalogue(session, [milk("10381", "4.98", "6"), milk("10794", "1.64", "1.2")])
    # The test shares one transaction (one now()), so age the first sync by hand
    session.execute(
        update(PriceSnapshot).values(captured_at=PriceSnapshot.captured_at - timedelta(days=1))
    )
    sync_catalogue(session, [milk("10381", "4.98", "6")])  # 10794 delisted

    assert [p.external_id for p in provider(session).search("leche")] == ["10381"]


def test_search_returns_the_closest_in_meaning(session: Session) -> None:
    sync_catalogue(
        session,
        [
            milk("1", "0.83", "1"),
            product("2", "Huevos grandes L", "3.05", "12", Unit.UNIT),
            product("3", "Huevos de codorniz", "1.85", "18", Unit.UNIT),
            product("4", "Pechuga de pollo", "6.66", "500", Unit.G),
        ],
    )

    found = provider(session).search("huevos", limit=2)

    assert {p.external_id for p in found} == {"2", "3"}
    assert [p.external_id for p in found] == ["3", "2"]  # then cheapest per unit first


def test_names_with_the_words_come_first_plainest_first(session: Session) -> None:
    sync_catalogue(
        session,
        [
            product("1", "Tortitas de arroz Hacendado", "1.10", "124", Unit.G),
            product("2", "Arroz con leche Hacendado", "1.50", "500", Unit.G),
            product("3", "Arroz redondo Hacendado", "1.20", "1000", Unit.G),
            product("4", "Leche entera Hacendado", "0.96", "1", Unit.L),
        ],
    )

    found = provider(session).search("arroz", limit=1)

    assert [p.name for p in found] == ["Arroz redondo Hacendado"]
    # Fewer named hits than the limit: the closest in meaning fill the rest
    assert len(provider(session).search("arroz redondo", limit=3)) == 3


def test_only_new_or_renamed_products_are_embedded(session: Session) -> None:
    sync_catalogue(session, [milk("1", "0.83", "1"), milk("2", "0.90", "1")])
    embed_all(session)
    assert embed_missing(session, fake_embed) == 0

    renamed = product("1", "Leche entera Hacendado", "0.95", "1", Unit.L)
    sync_catalogue(session, [renamed, milk("2", "0.92", "1")])  # 2: new price, same name

    missing = select(Product.external_id).where(Product.embedding.is_(None))
    assert session.scalars(missing).all() == ["1"]
    assert embed_missing(session, fake_embed) == 1


def test_products_without_a_vector_are_not_searched(session: Session) -> None:
    sync_catalogue(session, [milk("1", "0.83", "1")])

    assert MercadonaProvider(session, fake_embed).search("leche") == []
