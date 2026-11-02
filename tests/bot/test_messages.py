from datetime import date

import pytest

from homeops.bot.messages import expiry_note, format_expiring, format_pantry, split_message
from homeops.db.models import Location, Unit
from homeops.tools.pantry import PantryItemView


def _item(
    name: str,
    days_left: int | None,
    *,
    location: Location = Location.FRIDGE,
    estimated: bool = False,
    quantity: float = 1,
    unit: Unit = Unit.UNIT,
) -> PantryItemView:
    return PantryItemView(
        id=1,
        name=name,
        quantity=quantity,
        unit=unit,
        location=location,
        expires_at=None if days_left is None else date(2026, 11, 1),
        expiry_estimated=estimated,
        days_left=days_left,
    )


@pytest.mark.parametrize(
    ("days", "estimated", "expected"),
    [
        (None, False, ""),
        (-3, False, "caducó hace 3 días"),
        (-1, False, "caducó ayer"),
        (0, False, "caduca hoy"),
        (1, True, "caduca mañana (aprox.)"),
        (5, False, "caduca en 5 días"),
    ],
)
def test_expiry_note(days: int | None, estimated: bool, expected: str) -> None:
    assert expiry_note(_item("Leche", days, estimated=estimated)) == expected


def test_format_pantry_groups_by_location_in_a_fixed_order() -> None:
    text = format_pantry(
        [
            _item("Arroz", None, location=Location.PANTRY, quantity=1, unit=Unit.KG),
            _item("Leche entera", 4, quantity=1.5, unit=Unit.L),
        ]
    )

    assert text == (
        "🧊 Nevera\n• Leche entera — 1,5 l · caduca en 4 días\n\n🥫 Despensa\n• Arroz — 1 kg"
    )


def test_format_pantry_and_expiring_when_empty() -> None:
    assert "vacía" in format_pantry([])
    assert format_expiring([], 7) == "Nada caduca en los próximos 7 días. 👍"


def test_format_expiring_shows_where_each_item_is() -> None:
    text = format_expiring([_item("Pollo", 0, location=Location.FREEZER, quantity=500)], 3)

    assert text.splitlines() == [
        "⏰ Caduca en los próximos 3 días:",
        "• Pollo — 500 ud · ❄️ Congelador · caduca hoy",
    ]


def test_long_text_is_split_at_line_breaks_under_the_limit() -> None:
    rows = [f"• Leche semidesnatada Hacendado {n} — 6 l · caduca en 12 días 🥛" for n in range(150)]
    text = "\n".join(["🥫 Despensa", *rows])

    pieces = split_message(text)

    assert len(pieces) > 1
    assert all(len(p.encode("utf-16-le")) // 2 <= 4096 for p in pieces)
    assert "\n".join(pieces) == text  # nothing lost, nothing reordered
    assert split_message("corto") == ["corto"]
