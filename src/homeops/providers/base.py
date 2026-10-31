"""What every price source gives: products of one store, with pack price and size."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from homeops.db.models import Unit
from homeops.units import convert

# Unit prices are per kg, per l or per unit, as Spanish shelf labels show them
_PRICE_UNIT = {Unit.G: Unit.KG, Unit.ML: Unit.L}
_CENT = Decimal("0.01")


@dataclass(frozen=True, slots=True)
class StoreProduct:
    store: str  # "mercadona", "dia", ...
    external_id: str  # the store's own id
    name: str
    brand: str | None
    price: Decimal  # euros per pack
    unit_size: Decimal  # what one pack holds, in `unit`: 1 (l), 500 (g), 12 (unit)
    unit: Unit

    @property
    def price_unit(self) -> Unit:
        return _PRICE_UNIT.get(self.unit, self.unit)

    @property
    def unit_price(self) -> Decimal:
        """Euros per kg, l or unit: the fair way to compare packs of different sizes."""
        size = convert(self.unit_size, self.unit, self.price_unit)
        return (self.price / size).quantize(_CENT)


class PriceProvider(Protocol):
    """One store's catalogue. Adapters: mock (fixtures), later Mercadona and others."""

    store: str

    def search(self, query: str, limit: int = 5) -> list[StoreProduct]:
        """Products matching `query` ("leche", "pechuga de pollo"), cheapest per kg/l/unit first."""
        ...
