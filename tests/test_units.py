from decimal import Decimal

import pytest

from homeops.db.models import Unit
from homeops.units import IncompatibleUnitsError, compatible, convert


@pytest.mark.parametrize(
    ("quantity", "source", "target", "expected"),
    [
        ("200", Unit.G, Unit.KG, "0.2"),
        ("1.5", Unit.L, Unit.ML, "1500"),
        ("3", Unit.UNIT, Unit.UNIT, "3"),
        ("250", Unit.ML, Unit.ML, "250"),
    ],
)
def test_convert(quantity: str, source: Unit, target: Unit, expected: str) -> None:
    assert convert(Decimal(quantity), source, target) == Decimal(expected)


def test_incompatible_units_raise() -> None:
    assert not compatible(Unit.L, Unit.KG)
    with pytest.raises(IncompatibleUnitsError, match="cannot convert unit to l"):
        convert(Decimal(2), Unit.UNIT, Unit.L)
