from decimal import Decimal

import pytest

from homeops.db.models import Unit
from homeops.providers import MockPriceProvider, PriceProvider, StoreProduct
from homeops.providers.mock import mock_stores


def product(price: str, size: str, unit: Unit) -> StoreProduct:
    return StoreProduct("x", "1", "x", None, Decimal(price), Decimal(size), unit)


def test_unit_price_per_kg_l_or_unit() -> None:
    assert product("1.45", "300", Unit.G).unit_price == Decimal("4.83")  # €/kg
    assert product("0.99", "1", Unit.L).unit_price == Decimal("0.99")  # €/l
    assert product("0.75", "500", Unit.ML).unit_price == Decimal("1.50")
    assert product("2.85", "12", Unit.UNIT).unit_price == Decimal("0.24")  # €/unit
    assert product("1.45", "300", Unit.G).price_unit is Unit.KG


def test_catalogue_loads_two_stores() -> None:
    assert mock_stores() == ["mercadona", "dia"]
    for store in mock_stores():
        products = MockPriceProvider(store).products
        assert len(products) > 40
        assert all(p.price > 0 and p.unit_size > 0 for p in products)
        assert len({p.external_id for p in products}) == len(products)


def test_search_cheapest_first() -> None:
    provider: PriceProvider = MockPriceProvider("mercadona")

    found = provider.search("pollo")

    assert [p.name for p in found] == ["Muslos de pollo", "Pechuga de pollo filetes"]
    assert found[0].unit_price == Decimal("3.50")


def test_search_both_ways_plurals_accents_and_limit() -> None:
    dia = MockPriceProvider("dia")

    assert dia.search("pimientos rojos asados")[0].name == "Pimiento rojo"
    assert dia.search("calabacin")[0].name == "Calabacín"
    assert len(dia.search("leche", limit=1)) == 1
    assert dia.search("caviar") == []


def test_stores_differ() -> None:
    assert MockPriceProvider("mercadona").search("lomos de salmón")
    assert MockPriceProvider("dia").search("lomos de salmón") == []
    with pytest.raises(ValueError, match="no mock products"):
        MockPriceProvider("alcampo")
