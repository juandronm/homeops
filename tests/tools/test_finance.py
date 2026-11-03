from datetime import date
from decimal import Decimal
from typing import get_args

import pytest

from homeops.agents.finance import said_amount, said_category, said_month
from homeops.tools.expiry import default_table
from homeops.tools.finance import (
    SPENDING,
    BudgetStatus,
    Spending,
    _month_start,
    format_status,
    split_by_category,
)


def status(**fields: object) -> BudgetStatus:
    base: dict[str, object] = {
        "status": "on_track",
        "month": date(2026, 11, 1),
        "budget": 400.0,
        "spent": 100.0,
        "remaining": 300.0,
        "forecast": 300.0,
        "days_left": 20,
    }
    return BudgetStatus.model_validate(base | fields)


def test_on_track_shows_spent_left_and_forecast() -> None:
    assert format_status(status()) == (
        "💶 Noviembre: llevas 100,00 € de 400,00 € (te quedan 300,00 €, 20 días). "
        "A este ritmo acabarás en 300,00 €: dentro del presupuesto."
    )


def test_at_risk_says_by_how_much() -> None:
    text = format_status(status(status="at_risk", forecast=460.0))
    assert text.endswith("⚠️ A este ritmo acabarás en 460,00 €, 60,00 € de más.")


def test_over_and_too_early_and_no_budget() -> None:
    over = format_status(status(status="over", spent=423.0, remaining=-23.0))
    assert over == "💶 Noviembre: llevas 423,00 € de 400,00 €. ⚠️ Te has pasado 23,00 €."
    early = format_status(status(forecast=None))
    assert early.endswith("Aún es pronto para prever el final de mes.")
    none = format_status(status(status="no_budget", budget=None, remaining=None, forecast=None))
    assert none.startswith("Noviembre: llevas 100,00 € gastados y no hay presupuesto.")


def test_a_month_without_a_year_is_the_next_one_with_that_name() -> None:
    today = date(2026, 11, 3)
    assert _month_start(today, None) == date(2026, 11, 1)
    assert _month_start(today, 12) == date(2026, 12, 1)
    assert _month_start(today, 1) == date(2027, 1, 1)


@pytest.mark.parametrize(
    ("amount", "said", "ok"),
    [
        (400, "el presupuesto es 400 €", True),
        (400.5, "pon 400,50 euros", True),
        (400.5, "pon 400.50 euros", True),
        (1000, "quiero gastar 1.000 €", True),
        (400, "¿cómo voy de presupuesto?", False),  # the model made the number up
        (350, "el presupuesto es 400 €", False),
    ],
)
def test_the_budget_amount_must_be_in_the_users_words(amount: float, said: str, ok: bool) -> None:
    assert said_amount(amount, said) is ok


@pytest.mark.parametrize(
    ("month", "said", "ok"),
    [
        (1, "quiero gastar 350 en enero", True),
        (12, "El presupuesto de Diciembre es 300", True),
        (1, "el presupuesto es 350", False),  # copied from the prompt's example
        (5, "mayo", True),
    ],
)
def test_a_budget_month_must_be_in_the_users_words(month: int, said: str, ok: bool) -> None:
    assert said_month(month, said) is ok


def test_every_food_category_has_one_spending_category() -> None:
    grouped = [food for foods in SPENDING.values() for food in foods]
    assert sorted(grouped) == sorted(default_table().categories)


def _euros(parts: dict[str, str]) -> dict[str, Decimal]:
    return {name: Decimal(euros) for name, euros in parts.items()}


@pytest.mark.parametrize(
    ("amount", "lines", "parts"),
    [
        # the rest of the till total (non-food, unpriced, unknown food) is «Otros»
        ("10.00", [("leche", "1.20"), ("yogur", "2.00"), ("pollo", "4.50"), (None, "1.00")],
         {"Lácteos y huevos": "3.20", "Carne y pescado": "4.50", "Otros": "2.30"}),
        ("5.00", [], {"Otros": "5.00"}),  # nothing readable per line
        # a discount printed apart: shared out, and the parts still add up to what was paid
        ("9.00", [("fruta", "5.00"), ("pan", "5.00")],
         {"Fruta y verdura": "4.50", "Pan y bollería": "4.50"}),
        ("1.00", [("fruta", "1.00"), ("pan", "1.00"), ("pollo", "1.00")],
         {"Fruta y verdura": "0.34", "Pan y bollería": "0.33", "Carne y pescado": "0.33"}),
    ],
)  # fmt: skip
def test_a_receipt_split_by_category(
    amount: str, lines: list[tuple[str | None, str]], parts: dict[str, str]
) -> None:
    split = split_by_category(Decimal(amount), [(food, Decimal(t)) for food, t in lines])
    assert split == _euros(parts)
    assert sum(split.values()) == Decimal(amount)


def test_the_status_says_where_the_money_went_biggest_first() -> None:
    text = format_status(status(by_category={"Otros": 10.0, "Carne y pescado": 60.0}))
    assert text.endswith("\nEn qué: Carne y pescado 60,00 € · Otros 10,00 €.")


@pytest.mark.parametrize(
    ("category", "said", "ok"),
    [
        ("Carne y pescado", "50 € para carne", True),
        ("Lácteos y huevos", "máximo 30 en lacteos", True),  # accents don't matter
        ("Lácteos y huevos", "40 € para leche y yogures", True),  # a food in it
        ("Despensa", "100 € para limpieza", False),  # not food: the model guessed
        ("Bebidas", "el presupuesto es 400", False),
    ],
)
def test_a_budget_category_must_be_in_the_users_words(category: str, said: str, ok: bool) -> None:
    assert said_category(category, said) is ok


def test_spending_categories_are_the_ones_the_tool_accepts() -> None:
    assert list(get_args(Spending)) == list(SPENDING)


def test_a_category_budget_shows_next_to_its_spending() -> None:
    text = format_status(
        status(by_category={"Bebidas": 35.0}, category_budgets={"Bebidas": 30.0, "Despensa": 20.0})
    )
    assert text.endswith("\nEn qué: Bebidas 35,00 € de 30,00 € ⚠️ · Despensa 0,00 € de 20,00 €.")
