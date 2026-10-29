from datetime import date

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db import Household, Location, PantryItem, Unit
from homeops.tools.pantry import (
    AddItemsArgs,
    ConsumeItemArgs,
    GetExpiringArgs,
    ListPantryArgs,
    NewItem,
    RemoveItemArgs,
    add_items,
    consume_item,
    get_expiring,
    household_today,
    list_pantry,
    remove_item,
)

pytestmark = pytest.mark.db

TODAY = date(2026, 10, 28)


@pytest.fixture
def hid(session: Session) -> int:
    household = Household(name="Casa")
    session.add(household)
    session.flush()
    return household.id


def _add(session: Session, hid: int, *items: NewItem, location: Location | None = None) -> None:
    add_items(session, hid, AddItemsArgs(items=list(items), location=location), today=TODAY)


def _stock(session: Session, hid: int) -> dict[str, float]:
    rows = session.scalars(select(PantryItem).where(PantryItem.household_id == hid))
    totals: dict[str, float] = {}
    for row in rows:
        totals[row.name] = totals.get(row.name, 0) + float(row.quantity)
    return totals


# ----------------------------------------------------------------------- add


def test_add_items_uses_defaults(session: Session, hid: int) -> None:
    result = add_items(
        session,
        hid,
        AddItemsArgs(
            items=[
                NewItem(name="leche  entera", quantity=2, unit=Unit.L),
                NewItem(name="pollo", quantity=1, unit=Unit.KG, location=Location.FREEZER),
            ],
            location=Location.FRIDGE,
        ),
        today=TODAY,
    )

    milk, chicken = result.items
    assert (milk.name, milk.quantity, milk.location) == ("Leche entera", 2.0, Location.FRIDGE)
    assert chicken.location is Location.FREEZER  # per-item location wins
    # No date given: estimated from the shelf-life table for where it is kept
    assert (milk.days_left, milk.expiry_estimated) == (90, True)
    assert (chicken.days_left, chicken.expiry_estimated) == (270, True)
    item = session.get_one(PantryItem, milk.id)
    assert item.purchased_at == TODAY
    assert item.household_id == hid


def test_add_items_puts_items_in_their_usual_place(session: Session, hid: int) -> None:
    result = add_items(
        session,
        hid,
        AddItemsArgs(
            items=[
                NewItem(name="Leche fresca", quantity=1, unit=Unit.L),
                NewItem(name="Atún en aceite", quantity=3, unit=Unit.UNIT),
                NewItem(name="Yogur", quantity=4, unit=Unit.UNIT, expires_at=date(2026, 11, 5)),
            ]
        ),
        today=TODAY,
    )

    milk, tuna, yogurt = result.items
    assert (milk.location, milk.days_left) == (Location.FRIDGE, 7)
    assert (tuna.location, tuna.days_left) == (Location.PANTRY, 730)
    # A printed date is kept as is and not flagged as an estimate
    assert (yogurt.location, yogurt.expires_at, yogurt.expiry_estimated) == (
        Location.FRIDGE,
        date(2026, 11, 5),
        False,
    )


def test_add_items_unknown_product(session: Session, hid: int) -> None:
    [plain] = add_items(
        session,
        hid,
        AddItemsArgs(items=[NewItem(name="Sobrasada", quantity=1, unit=Unit.UNIT)]),
        today=TODAY,
    ).items
    [classified] = add_items(
        session,
        hid,
        AddItemsArgs(items=[NewItem(name="Sobrasada", quantity=1, unit=Unit.UNIT)]),
        today=TODAY,
        classify=lambda name: "embutido",
    ).items

    # Without a classifier: pantry, no date. With one: the category's numbers.
    assert (plain.location, plain.expires_at, plain.expiry_estimated) == (
        Location.PANTRY,
        None,
        False,
    )
    assert (classified.location, classified.days_left, classified.expiry_estimated) == (
        Location.FRIDGE,
        30,
        True,
    )


def test_add_items_merges_identical_packs_only(session: Session, hid: int) -> None:
    _add(session, hid, NewItem(name="Huevos", quantity=6, unit=Unit.UNIT))
    _add(session, hid, NewItem(name="huevo", quantity=12, unit=Unit.UNIT))  # merged
    _add(  # different expiry: a separate pack
        session, hid, NewItem(name="Huevos", quantity=6, unit=Unit.UNIT, expires_at=TODAY)
    )

    rows = session.scalars(select(PantryItem).where(PantryItem.household_id == hid)).all()
    assert sorted(float(r.quantity) for r in rows) == [6.0, 18.0]


# ------------------------------------------------------------------- consume


def test_consume_part_of_item_converts_units(session: Session, hid: int) -> None:
    _add(session, hid, NewItem(name="Arroz", quantity=1, unit=Unit.KG))

    result = consume_item(
        session, hid, ConsumeItemArgs(name="arroz", quantity=200, unit=Unit.G), today=TODAY
    )

    assert result.status == "consumed"
    assert (result.consumed, result.unit) == (200.0, Unit.G)
    assert result.remaining[0].quantity == 0.8
    assert result.remaining[0].unit is Unit.KG


def test_consume_without_quantity_uses_everything(session: Session, hid: int) -> None:
    _add(session, hid, NewItem(name="Leche", quantity=2, unit=Unit.L))

    result = consume_item(session, hid, ConsumeItemArgs(name="leche"), today=TODAY)

    assert (result.status, result.consumed, result.remaining) == ("consumed", 2.0, [])
    assert _stock(session, hid) == {}


def test_consume_takes_soonest_expiring_pack_first(session: Session, hid: int) -> None:
    _add(
        session,
        hid,
        NewItem(name="Yogur", quantity=4, unit=Unit.UNIT, expires_at=date(2026, 11, 10)),
        NewItem(name="Yogur", quantity=2, unit=Unit.UNIT, expires_at=date(2026, 10, 30)),
    )

    # The benchmark case qwen3:8b got wrong in Phase 0: plural, no unit
    result = consume_item(session, hid, ConsumeItemArgs(name="yogures", quantity=3), today=TODAY)

    assert result.status == "consumed"
    [left] = result.remaining
    assert (left.quantity, left.expires_at) == (3.0, date(2026, 11, 10))


def test_consume_more_than_available_reports_shortfall(session: Session, hid: int) -> None:
    _add(session, hid, NewItem(name="Huevos", quantity=2, unit=Unit.UNIT))

    result = consume_item(session, hid, ConsumeItemArgs(name="huevos", quantity=5), today=TODAY)

    assert (result.consumed, result.shortfall, result.remaining) == (2.0, 3.0, [])


def test_consume_rejects_incompatible_unit(session: Session, hid: int) -> None:
    _add(session, hid, NewItem(name="Leche", quantity=1, unit=Unit.L))

    result = consume_item(
        session, hid, ConsumeItemArgs(name="leche", quantity=2, unit=Unit.UNIT), today=TODAY
    )

    assert result.status == "unit_mismatch"
    assert _stock(session, hid) == {"Leche": 1.0}  # nothing changed


def test_consume_asks_when_name_is_ambiguous(session: Session, hid: int) -> None:
    _add(
        session,
        hid,
        NewItem(name="Leche de avena", quantity=1, unit=Unit.L),
        NewItem(name="Leche sin lactosa", quantity=1, unit=Unit.L),
    )

    result = consume_item(session, hid, ConsumeItemArgs(name="leche"), today=TODAY)

    assert result.status == "ambiguous"
    assert result.candidates == ["Leche de avena", "Leche sin lactosa"]
    assert len(_stock(session, hid)) == 2


def test_consume_prefers_exact_name_over_longer_ones(session: Session, hid: int) -> None:
    _add(
        session,
        hid,
        NewItem(name="Leche", quantity=1, unit=Unit.L),
        NewItem(name="Leche de avena", quantity=1, unit=Unit.L),
    )

    result = consume_item(session, hid, ConsumeItemArgs(name="leche"), today=TODAY)

    assert (result.status, result.name) == ("consumed", "Leche")
    assert _stock(session, hid) == {"Leche de avena": 1.0}


def test_consume_unknown_item(session: Session, hid: int) -> None:
    result = consume_item(session, hid, ConsumeItemArgs(name="caviar"), today=TODAY)

    assert (result.status, result.candidates) == ("not_found", [])


def test_tools_only_see_their_own_household(session: Session, hid: int) -> None:
    other = Household(name="Vecinos")
    session.add(other)
    session.flush()
    _add(session, other.id, NewItem(name="Leche", quantity=1, unit=Unit.L))

    result = consume_item(session, hid, ConsumeItemArgs(name="leche"), today=TODAY)

    assert result.status == "not_found"
    assert list_pantry(session, hid, ListPantryArgs(), today=TODAY) == []


# -------------------------------------------------------------------- remove


def test_remove_item_deletes_all_packs(session: Session, hid: int) -> None:
    _add(
        session,
        hid,
        NewItem(name="Pan", quantity=1, unit=Unit.UNIT, expires_at=date(2026, 10, 29)),
        NewItem(name="Pan", quantity=1, unit=Unit.UNIT, expires_at=date(2026, 10, 31)),
        NewItem(name="Queso", quantity=250, unit=Unit.G),
    )

    result = remove_item(session, hid, RemoveItemArgs(name="pan"), today=TODAY)

    assert result.status == "removed"
    assert len(result.removed) == 2
    assert _stock(session, hid) == {"Queso": 250.0}


# ----------------------------------------------------------- list / expiring


def test_list_pantry_filters_by_location(session: Session, hid: int) -> None:
    _add(session, hid, NewItem(name="Leche", quantity=1, unit=Unit.L), location=Location.FRIDGE)
    _add(session, hid, NewItem(name="Arroz", quantity=1, unit=Unit.KG))

    everything = list_pantry(session, hid, ListPantryArgs(), today=TODAY)
    fridge = list_pantry(session, hid, ListPantryArgs(location=Location.FRIDGE), today=TODAY)

    assert {i.name for i in everything} == {"Leche", "Arroz"}
    assert [i.name for i in fridge] == ["Leche"]


def test_list_pantry_filters_by_name(session: Session, hid: int) -> None:
    _add(
        session,
        hid,
        NewItem(name="Leche entera", quantity=1, unit=Unit.L),
        NewItem(name="Leche semidesnatada", quantity=1, unit=Unit.L),
        NewItem(name="Huevos", quantity=12, unit=Unit.UNIT),
    )

    milk = list_pantry(session, hid, ListPantryArgs(name="leche"), today=TODAY)

    assert sorted(i.name for i in milk) == ["Leche entera", "Leche semidesnatada"]
    assert list_pantry(session, hid, ListPantryArgs(name="atún"), today=TODAY) == []


def test_get_expiring_includes_expired_and_sorts_soonest_first(session: Session, hid: int) -> None:
    _add(
        session,
        hid,
        NewItem(name="Yogur", quantity=1, unit=Unit.UNIT, expires_at=date(2026, 11, 3)),
        NewItem(name="Jamón", quantity=100, unit=Unit.G, expires_at=date(2026, 10, 26)),
        NewItem(name="Queso", quantity=1, unit=Unit.UNIT, expires_at=date(2026, 12, 1)),
        NewItem(name="Sal", quantity=1, unit=Unit.KG),  # no expiry: never listed
    )

    result = get_expiring(session, hid, GetExpiringArgs(days=7), today=TODAY)

    assert [(i.name, i.days_left) for i in result] == [("Jamón", -2), ("Yogur", 6)]


def test_household_today_uses_household_timezone(session: Session) -> None:
    # UTC+14 and UTC-11 are 25 h apart, so their dates always differ
    ahead = Household(name="Kiribati", timezone="Pacific/Kiritimati")
    behind = Household(name="Samoa", timezone="Pacific/Pago_Pago")
    session.add_all([ahead, behind])
    session.flush()

    assert household_today(session, ahead.id) > household_today(session, behind.id)


def test_add_items_counts_expiry_from_the_purchase_date(session: Session, hid: int) -> None:
    sunday = date(2026, 10, 25)
    [milk] = add_items(
        session,
        hid,
        AddItemsArgs(
            items=[NewItem(name="Leche fresca", quantity=1, unit=Unit.L)], purchased_at=sunday
        ),
        today=TODAY,
    ).items
    [eggs] = add_items(  # a misread date in the future counts as today
        session,
        hid,
        AddItemsArgs(
            items=[NewItem(name="Huevos", quantity=6, unit=Unit.UNIT)],
            purchased_at=date(2027, 1, 1),
        ),
        today=TODAY,
    ).items

    assert milk.expires_at == date(2026, 11, 1)  # 7 days after Sunday, not after today
    assert session.get_one(PantryItem, milk.id).purchased_at == sunday
    assert session.get_one(PantryItem, eggs.id).purchased_at == TODAY
