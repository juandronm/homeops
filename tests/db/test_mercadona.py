from datetime import timedelta
from decimal import Decimal

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from homeops.db import PriceSnapshot, Product, Unit
from homeops.providers import MercadonaProvider
from homeops.providers.base import StoreProduct
from homeops.providers.mercadona import sync_catalogue

pytestmark = pytest.mark.db


def milk(external_id: str, price: str, litres: str) -> tuple[StoreProduct, str]:
    product = StoreProduct(
        "mercadona",
        external_id,
        "Leche semidesnatada Hacendado",
        None,
        Decimal(price),
        Decimal(litres),
        Unit.L,
    )
    return product, "Leche semidesnatada"


def test_sync_twice_keeps_one_product_and_adds_prices(session: Session) -> None:
    assert sync_catalogue(session, [milk("10382", "0.83", "1"), milk("10382", "0.83", "1")]) == 1
    sync_catalogue(session, [milk("10382", "0.89", "1")])

    assert (
        session.scalar(
            select(func.count()).select_from(Product).where(Product.store == "mercadona")
        )
        == 1
    )
    prices = session.scalars(select(PriceSnapshot.price).order_by(PriceSnapshot.id)).all()
    assert prices == [Decimal("0.83"), Decimal("0.89")]


def test_search_uses_latest_price_cheapest_per_litre_first(session: Session) -> None:
    sync_catalogue(session, [milk("10381", "4.98", "6"), milk("10794", "1.64", "1.2")])
    sync_catalogue(session, [milk("10381", "6.00", "6"), milk("10794", "1.10", "1.2")])

    found = MercadonaProvider(session).search("leche")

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

    assert [p.external_id for p in MercadonaProvider(session).search("leche")] == ["10381"]
