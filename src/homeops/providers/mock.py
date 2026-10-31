"""Deterministic prices from `homeops/data/mock_prices.csv`, for tests and demos."""

import csv
from decimal import Decimal
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from homeops.db.models import Unit
from homeops.providers.base import StoreProduct
from homeops.tools.matching import matches


@lru_cache
def _catalogue(path: Path | None = None) -> tuple[StoreProduct, ...]:
    source = path or files("homeops.data").joinpath("mock_prices.csv")
    lines = source.read_text(encoding="utf-8").splitlines()
    rows = csv.DictReader(line for line in lines if not line.startswith("#"))
    return tuple(
        StoreProduct(
            store=row["store"],
            external_id=row["external_id"],
            name=row["name"],
            brand=row["brand"] or None,
            price=Decimal(row["price"]),
            unit_size=Decimal(row["unit_size"]),
            unit=Unit(row["unit"]),
        )
        for row in rows
    )


def mock_stores(path: Path | None = None) -> list[str]:
    return list(dict.fromkeys(p.store for p in _catalogue(path)))


class MockPriceProvider:
    def __init__(self, store: str, path: Path | None = None) -> None:
        self.store = store
        self.products = [p for p in _catalogue(path) if p.store == store]
        if not self.products:
            raise ValueError(f"no mock products for store {store!r}")

    def search(self, query: str, limit: int = 5) -> list[StoreProduct]:
        # Word matching both ways: "pollo" finds "Pechuga de pollo filetes",
        # and "pimiento rojo asado" still finds "Pimiento rojo"
        found = [p for p in self.products if matches(query, p.name)]
        return sorted(found, key=lambda p: (p.unit_price, p.name))[:limit]
