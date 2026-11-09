"""Low stock from purchase rhythm: plain code over real Postgres."""

from datetime import date, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db import Household, PantryItem, Purchase, Unit
from homeops.tools.pantry import AddItemsArgs, NewItem, RemoveItemArgs, add_items, remove_item
from homeops.tools.stock import low_stock

pytestmark = pytest.mark.db

TODAY = date(2026, 11, 25)


@pytest.fixture
def hid(session: Session) -> int:
    household = Household(name="Casa")
    session.add(household)
    session.flush()
    return household.id


def _bought(
    session: Session, hid: int, *days_ago: int, qty: str = "2", unit: Unit = Unit.L
) -> None:
    for back in days_ago:
        session.add(
            Purchase(
                household_id=hid,
                name="Leche entera",
                quantity=Decimal(qty),
                unit=unit,
                bought_on=TODAY - timedelta(days=back),
            )
        )
    session.flush()


def _have(session: Session, hid: int, qty: str, unit: Unit = Unit.L) -> None:
    session.add(PantryItem(household_id=hid, name="Leche entera", quantity=Decimal(qty), unit=unit))
    session.flush()


def test_a_weekly_staple_that_ran_out_is_low(session: Session, hid: int) -> None:
    _bought(session, hid, 22, 15, 8)

    [item] = low_stock(session, hid, TODAY)
    assert (item.name, item.every_days, item.left, item.unit) == ("Leche entera", 7, 0, Unit.L)


def test_nearly_gone_counts_but_enough_left_does_not(session: Session, hid: int) -> None:
    _bought(session, hid, 22, 15, 8)
    _have(session, hid, "500", Unit.ML)  # a quarter of the usual 2 l, in another unit
    assert [i.left for i in low_stock(session, hid, TODAY)] == [0.5]

    _have(session, hid, "1")  # 1.5 l in all
    assert low_stock(session, hid, TODAY) == []


@pytest.mark.parametrize(
    "days_ago",
    [
        (22, 15),  # bought twice: not a staple yet
        (17, 10, 3),  # last bought 3 days ago, every 7: not due yet
        (40, 33, 26),  # not bought for 26 days, more than twice its rhythm: dropped
        (100, 93, 86),  # outside the 60-day window
    ],
)
def test_not_low(session: Session, hid: int, days_ago: tuple[int, ...]) -> None:
    _bought(session, hid, *days_ago)
    assert low_stock(session, hid, TODAY) == []


def test_two_lines_on_one_day_are_one_buy(session: Session, hid: int) -> None:
    _bought(session, hid, 15, 15, 8)  # only two buy days
    assert low_stock(session, hid, TODAY) == []


def test_adding_items_logs_a_purchase_that_outlives_the_pack(session: Session, hid: int) -> None:
    items = [NewItem(name="leche entera", quantity=2, unit=Unit.L)]
    add_items(session, hid, AddItemsArgs(items=items), today=TODAY)

    [row] = session.scalars(select(Purchase))
    assert (row.name, row.quantity, row.unit, row.bought_on) == (
        "Leche entera",
        Decimal(2),
        Unit.L,
        TODAY,
    )


def test_removing_on_the_day_it_was_added_drops_the_purchase(session: Session, hid: int) -> None:
    _bought(session, hid, 8)  # an earlier, real buy stays
    items = [NewItem(name="leche entera", quantity=2, unit=Unit.L)]
    add_items(session, hid, AddItemsArgs(items=items), today=TODAY)

    remove_item(session, hid, RemoveItemArgs(name="leche entera"), today=TODAY)

    assert [p.bought_on for p in session.scalars(select(Purchase))] == [TODAY - timedelta(days=8)]
