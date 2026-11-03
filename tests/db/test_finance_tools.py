from datetime import date, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db import Budget, Expense, Household
from homeops.tools.finance import MONTHS, SetBudgetArgs, budget_status, cart_warning, set_budget
from homeops.tools.pantry import household_today
from homeops.tools.report import format_report, monthly_report, report_chart

pytestmark = pytest.mark.db


@pytest.fixture
def hid(session: Session) -> int:
    household = Household(name="Casa")
    session.add(household)
    session.flush()
    return household.id


def spend(session: Session, hid: int, amount: str, on: date, **by_category: str) -> None:
    session.add(
        Expense(household_id=hid, amount=Decimal(amount), spent_on=on, by_category=by_category)
    )
    session.flush()


def test_setting_a_budget_twice_keeps_one_row(session: Session, hid: int) -> None:
    set_budget(session, hid, SetBudgetArgs(amount=400))
    status = set_budget(session, hid, SetBudgetArgs(amount=350.5))

    rows = session.scalars(select(Budget).where(Budget.household_id == hid)).all()
    assert [(b.month, b.amount) for b in rows] == [
        (household_today(session, hid).replace(day=1), Decimal("350.50"))
    ]
    assert status.budget == 350.5


def test_status_sums_this_month_and_forecasts_at_this_pace(session: Session, hid: int) -> None:
    session.add(Budget(household_id=hid, month=date(2026, 11, 1), amount=Decimal("400")))
    spend(session, hid, "100.00", date(2026, 11, 2))
    spend(session, hid, "50.00", date(2026, 11, 9))
    spend(session, hid, "999.00", date(2026, 10, 31))  # last month: not counted

    s = budget_status(session, hid, today=date(2026, 11, 10))

    assert (s.spent, s.remaining, s.days_left) == (150.0, 250.0, 20)
    assert s.forecast == 450.0  # 150 € in 10 days -> 450 € in 30
    assert s.status == "at_risk"


def test_too_early_to_forecast_and_over_budget(session: Session, hid: int) -> None:
    session.add(Budget(household_id=hid, month=date(2026, 11, 1), amount=Decimal("100")))
    spend(session, hid, "80.00", date(2026, 11, 1))  # the big first shop

    early = budget_status(session, hid, today=date(2026, 11, 3))
    assert (early.status, early.forecast) == ("on_track", None)

    spend(session, hid, "30.00", date(2026, 11, 4))
    assert budget_status(session, hid, today=date(2026, 11, 4)).status == "over"


def test_no_budget_still_shows_what_was_spent(session: Session, hid: int) -> None:
    spend(session, hid, "12.30", date(2026, 11, 2))

    s = budget_status(session, hid, today=date(2026, 11, 10))

    assert (s.status, s.spent, s.budget) == ("no_budget", 12.3, None)


def test_a_cart_is_flagged_only_when_it_breaks_the_budget(session: Session, hid: int) -> None:
    today = household_today(session, hid)
    assert cart_warning(session, hid, Decimal("50")) is None  # no budget yet

    session.add(Budget(household_id=hid, month=today.replace(day=1), amount=Decimal("400")))
    spend(session, hid, "380.00", today)
    assert cart_warning(session, hid, Decimal("20.00")) is None  # exactly the limit

    month = MONTHS[today.month - 1]
    assert cart_warning(session, hid, Decimal("52.40")) == (
        f"⚠️ Presupuesto de {month}: con esta compra llevarías 432,40 € de 400,00 € "
        "(32,40 € de más).",
        Decimal("32.40"),
    )
    spend(session, hid, "30.00", today)  # already over before the cart
    warning = cart_warning(session, hid, Decimal("1.00"))
    assert warning is not None and warning[0].endswith("411,00 € de 400,00 € (11,00 € de más).")


def test_status_adds_up_each_category_over_the_month(session: Session, hid: int) -> None:
    spend(session, hid, "10.00", date(2026, 11, 2), Bebidas="4.00", Otros="6.00")
    spend(session, hid, "5.50", date(2026, 11, 5), Bebidas="5.50")
    spend(session, hid, "99.00", date(2026, 10, 31), Bebidas="99.00")  # last month

    s = budget_status(session, hid, today=date(2026, 11, 10))

    assert s.by_category == {"Bebidas": 9.5, "Otros": 6.0}


def test_a_category_budget_is_its_own_row(session: Session, hid: int) -> None:
    set_budget(session, hid, SetBudgetArgs(amount=400))
    set_budget(session, hid, SetBudgetArgs(amount=50, category="Bebidas"))
    s = set_budget(session, hid, SetBudgetArgs(amount=60, category="Bebidas"))

    assert (s.budget, s.category_budgets) == (400.0, {"Bebidas": 60.0})


def test_the_report_compares_with_the_month_before(session: Session, hid: int) -> None:
    today = household_today(session, hid)
    month = today.replace(day=1)
    before = (month - timedelta(days=1)).replace(day=1)
    spend(session, hid, "30.00", month, Bebidas="10.00", Otros="20.00")
    spend(session, hid, "15.00", month, Bebidas="15.00")
    spend(session, hid, "60.00", before, Otros="60.00")
    session.add(Budget(household_id=hid, month=month, amount=Decimal(100)))
    session.add(Budget(household_id=hid, month=month, category="Bebidas", amount=Decimal(20)))

    r = monthly_report(session, hid)

    assert (r.receipts, r.status.spent, r.previous, r.so_far) == (2, 45.0, 60.0, True)
    text = format_report(r)
    assert f"Informe de {MONTHS[month.month - 1]} de {month.year} (hasta hoy)" in text
    assert "Gastado: 45,00 € en 2 tickets." in text
    assert "Presupuesto: 100,00 €, te quedan 55,00 €." in text
    assert f"En {MONTHS[before.month - 1]}: 60,00 € (15,00 € menos)." in text
    assert text.endswith("• Bebidas: 25,00 € (56 %), de 20,00 € ⚠️\n• Otros: 20,00 € (44 %)")
    chart = report_chart(r)
    assert chart is not None and chart.startswith(b"\x89PNG")

    empty = monthly_report(session, hid, month=(month.month % 12) + 1)  # next month's name
    assert format_report(empty).endswith(": no hay tickets guardados.")  # last year's: none
    assert report_chart(empty) is None
