"""Unit conversion between compatible units (g <-> kg, ml <-> l)."""

from decimal import Decimal

from homeops.db.models import Unit

_BASE: dict[Unit, tuple[str, Decimal]] = {
    Unit.G: ("mass", Decimal(1)),
    Unit.KG: ("mass", Decimal(1000)),
    Unit.ML: ("volume", Decimal(1)),
    Unit.L: ("volume", Decimal(1000)),
    Unit.UNIT: ("count", Decimal(1)),
}


class IncompatibleUnitsError(ValueError):
    def __init__(self, source: Unit, target: Unit) -> None:
        super().__init__(f"cannot convert {source.value} to {target.value}")
        self.source = source
        self.target = target


def compatible(a: Unit, b: Unit) -> bool:
    return _BASE[a][0] == _BASE[b][0]


def convert(quantity: Decimal, source: Unit, target: Unit) -> Decimal:
    """`convert(Decimal(200), Unit.G, Unit.KG) == Decimal("0.2")`."""
    if not compatible(source, target):
        raise IncompatibleUnitsError(source, target)
    return quantity * _BASE[source][1] / _BASE[target][1]
