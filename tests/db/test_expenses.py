from datetime import date, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from homeops.agents.inventory import save_receipt
from homeops.db import Budget, Expense, Household, PantryItem, Unit
from homeops.tools.pantry import household_today
from homeops.vision.draft import DraftItem, ReceiptDraft

pytestmark = pytest.mark.db


@pytest.fixture
def hid(session: Session) -> int:
    household = Household(name="Casa")
    session.add(household)
    session.flush()
    return household.id


def draft(total: float | None, lines_sum: float, purchase_date: date | None) -> ReceiptDraft:
    return ReceiptDraft(
        store="Mercadona",
        purchase_date=purchase_date,
        total=total,
        lines_sum=lines_sum,
        totals_match=None,
        items=[DraftItem(name="Leche entera", quantity=1, unit=Unit.L, line_total=0.99)],
    )


def expenses(session: Session, hid: int) -> list[tuple[Decimal, str | None, date]]:
    rows = session.scalars(select(Expense).where(Expense.household_id == hid).order_by(Expense.id))
    return [(e.amount, e.store, e.spent_on) for e in rows]


def test_a_saved_receipt_logs_what_the_till_charged(session: Session, hid: int) -> None:
    save_receipt(session, hid, draft(23.45, 23.40, date(2026, 10, 19)), None)

    assert expenses(session, hid) == [(Decimal("23.45"), "Mercadona", date(2026, 10, 19))]


def test_a_saved_receipt_is_split_by_category(session: Session, hid: int) -> None:
    receipt = draft(23.45, 23.40, date(2026, 10, 19))
    receipt.items.append(DraftItem(name="Producto raro", quantity=1, unit=Unit.UNIT))  # no price

    save_receipt(session, hid, receipt, lambda _: None)  # the model cannot place it either

    [expense] = session.scalars(select(Expense).where(Expense.household_id == hid))
    assert expense.by_category == {"Lácteos y huevos": "0.99", "Otros": "22.46"}


def test_no_total_uses_the_lines_and_a_future_date_means_today(session: Session, hid: int) -> None:
    today = household_today(session, hid)

    save_receipt(session, hid, draft(None, 7.3, today + timedelta(days=30)), None)

    assert expenses(session, hid) == [(Decimal("7.30"), "Mercadona", today)]


def test_the_same_receipt_twice_is_one_expense(session: Session, hid: int) -> None:
    receipt = draft(23.45, 23.40, date(2026, 10, 19))
    assert save_receipt(session, hid, receipt, None) is not None
    # resent photo, or another family member
    assert save_receipt(session, hid, receipt, None) is None
    save_receipt(session, hid, draft(9.10, 9.10, date(2026, 10, 19)), None)  # another shop

    assert [amount for amount, _, _ in expenses(session, hid)] == [
        Decimal("23.45"),
        Decimal("9.10"),
    ]
    milk = session.scalars(select(PantryItem).where(PantryItem.household_id == hid)).all()
    assert sum(item.quantity for item in milk) == 2  # one litre per distinct receipt


def test_nothing_readable_logs_nothing(session: Session, hid: int) -> None:
    save_receipt(session, hid, draft(None, 0, None), None)

    assert expenses(session, hid) == []


def test_one_whole_month_budget_per_month_plus_any_categories(session: Session, hid: int) -> None:
    november = date(2026, 11, 1)
    session.add_all(
        [
            Budget(household_id=hid, month=november, amount=Decimal(400)),
            Budget(household_id=hid, month=november, category="limpieza", amount=Decimal(40)),
        ]
    )
    session.flush()

    session.add(Budget(household_id=hid, month=november, amount=Decimal(500)))
    with pytest.raises(IntegrityError, match="uq_budgets_household_id"):
        session.flush()  # NULLS NOT DISTINCT: the second whole-month budget is refused
