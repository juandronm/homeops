"""Budget tools: set a month's spending limit, and how the month is going.

Plain arithmetic over `expenses` (confirmed receipts) and `budgets`: a budget for
the whole month, and optional ones per spending category (`split_by_category`).
"""

import calendar
from collections.abc import Iterable
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import Session

from homeops.db.models import Budget, Expense
from homeops.tools.pantry import household_today
from homeops.vision.draft import format_euros

MONTHS = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
]  # fmt: skip
# One big shop early in the month would forecast several times the real total
FORECAST_FROM_DAY = 7
CENT = Decimal("0.01")

# Spending categories, grouping the shelf-life table's food categories. Each receipt line
# gets its food category the way the pantry does (`estimate_expiry`: the table's keywords
# first, the model only for names the table does not know)
Spending = Literal[
    "Fruta y verdura", "Carne y pescado", "Lácteos y huevos", "Pan y bollería", "Despensa",
    "Congelados y preparados", "Bebidas",
]  # fmt: skip
SPENDING: dict[str, tuple[str, ...]] = {
    "Fruta y verdura": (
        "fruta", "frutos_rojos", "verdura", "verdura_hoja", "hierbas", "tuberculos",
    ),
    "Carne y pescado": (
        "carne", "carne_picada", "pollo", "salchichas", "fiambre", "embutido",
        "pescado", "pescado_ahumado", "marisco", "tofu",
    ),
    "Lácteos y huevos": (
        "leche", "leche_fresca", "bebida_vegetal", "yogur", "nata", "queso", "queso_fresco",
        "mantequilla", "huevos",
    ),
    "Pan y bollería": ("pan", "pan_de_molde", "bolleria", "galletas_cereales"),
    "Despensa": (
        "pasta_arroz", "legumbres", "basicos", "aceite_vinagre", "conservas", "salsas",
        "cafe_te", "snacks",
    ),
    "Congelados y preparados": ("congelados", "platos_preparados", "pizza_fresca"),
    "Bebidas": ("bebidas", "zumo", "zumo_fresco"),
}  # fmt: skip
# Non-food (cleaning, bags), food nobody could place, and lines without a price
OTHER = "Otros"
SPENDING_OF = {food: name for name, foods in SPENDING.items() for food in foods}


def split_by_category(
    amount: Decimal, lines: Iterable[tuple[str | None, Decimal]]
) -> dict[str, Decimal]:
    """What a receipt cost per spending category; the parts always add up to `amount`.

    `lines`: (shelf-life food category or None, line total) for each priced food line.
    """
    parts: dict[str, Decimal] = {}
    for food, total in lines:
        if total > 0:
            name = SPENDING_OF.get(food or "", OTHER)
            parts[name] = parts.get(name, Decimal(0)) + total
    priced = sum(parts.values(), Decimal(0))
    if priced > amount:  # discounts printed apart from the lines: share them out
        parts = {name: (part * amount / priced).quantize(CENT) for name, part in parts.items()}
        largest = max(parts, key=parts.__getitem__)
        parts[largest] += amount - sum(parts.values(), Decimal(0))  # the rounding cents
    elif priced < amount:
        parts[OTHER] = parts.get(OTHER, Decimal(0)) + amount - priced
    return parts


class SetBudgetArgs(BaseModel):
    """Set how much the household wants to spend in a month: in all, or on one kind of food."""

    amount: float = Field(gt=0, le=100_000, description="Euros, as the user said it")
    month: int | None = Field(
        default=None, ge=1, le=12, description="1-12, only if the user named a month"
    )
    category: Spending | None = Field(
        default=None,
        description="Only for a limit on one kind of food («50 € para carne»); else omit",
    )


class GetBudgetStatusArgs(BaseModel):
    """This month's spending so far against its budget, and the month-end forecast."""


class BudgetStatus(BaseModel):
    status: Literal["no_budget", "on_track", "at_risk", "over"]
    month: date = Field(description="Its first day")
    budget: float | None
    spent: float
    remaining: float | None = Field(description="Negative when over")
    forecast: float | None = Field(description="Month-end total at this pace; None: too early")
    days_left: int
    by_category: dict[str, float] = Field(default_factory=dict, description="Spent per category")
    category_budgets: dict[str, float] = Field(default_factory=dict)


def _month_start(today: date, month: int | None) -> date:
    """A month named without a year is the next one with that name (January in November)."""
    if month is None:
        return today.replace(day=1)
    return date(today.year + (month < today.month), month, 1)


def set_budget(session: Session, household_id: int, args: SetBudgetArgs) -> BudgetStatus:
    today = household_today(session, household_id)
    month = _month_start(today, args.month)
    amount = Decimal(str(args.amount)).quantize(Decimal("0.01"))
    budget = session.scalar(
        select(Budget).where(
            Budget.household_id == household_id,
            Budget.month == month,
            Budget.category.is_not_distinct_from(args.category),
        )
    )
    if budget is None:
        session.add(
            Budget(household_id=household_id, month=month, category=args.category, amount=amount)
        )
    else:
        budget.amount = amount
    session.flush()
    return budget_status(session, household_id, today, month)


def budget_status(
    session: Session, household_id: int, today: date | None = None, month: date | None = None
) -> BudgetStatus:
    today = today or household_today(session, household_id)
    month = month or today.replace(day=1)
    days = calendar.monthrange(month.year, month.month)[1]
    end = month.replace(day=days)
    in_month = in_month_of(household_id, month)
    spent: Decimal = session.scalar(select(func.sum(Expense.amount)).where(*in_month)) or Decimal(0)
    # shortcut: sums the month's receipts in Python, fine for one household's few dozen;
    # use jsonb_each_text in SQL if months get thousands of receipts.
    by_category: dict[str, Decimal] = {}
    for parts in session.scalars(select(Expense.by_category).where(*in_month)):
        for name, euros in parts.items():
            by_category[name] = by_category.get(name, Decimal(0)) + Decimal(euros)
    budgets: dict[str | None, Decimal] = {
        category: amount
        for category, amount in session.execute(
            select(Budget.category, Budget.amount).where(
                Budget.household_id == household_id, Budget.month == month
            )
        )
    }
    limit = budgets.pop(None, None)
    current = month == today.replace(day=1)
    forecast: Decimal | None = None
    if current and today.day >= FORECAST_FROM_DAY:
        forecast = (spent / today.day * days).quantize(Decimal("0.01"))
    if limit is None:
        status: Literal["no_budget", "on_track", "at_risk", "over"] = "no_budget"
    elif spent > limit:
        status = "over"
    elif forecast is not None and forecast > limit:
        status = "at_risk"
    else:
        status = "on_track"
    return BudgetStatus(
        status=status,
        month=month,
        budget=float(limit) if limit is not None else None,
        spent=float(spent),
        remaining=float(limit - spent) if limit is not None else None,
        forecast=float(forecast) if forecast is not None else None,
        days_left=(end - today).days if current else 0,
        by_category={name: float(euros) for name, euros in by_category.items()},
        category_budgets={name: float(euros) for name, euros in budgets.items() if name},
    )


def in_month_of(household_id: int, month: date) -> tuple[ColumnElement[bool], ...]:
    """The filter for one household's receipts of the month that starts on `month`."""
    end = month.replace(day=calendar.monthrange(month.year, month.month)[1])
    return (
        Expense.household_id == household_id,
        Expense.spent_on >= month,
        Expense.spent_on <= end,
    )


def cart_warning(session: Session, household_id: int, total: Decimal) -> tuple[str, Decimal] | None:
    """(a line for the cart message, by how much) when buying it would break this month's budget."""
    # shortcut: approved carts not yet bought are not counted (carts have no bought flag),
    # so the same shop is never counted twice; count them once receipts link to carts.
    s = budget_status(session, household_id)
    if s.budget is None:
        return None
    after = Decimal(str(s.spent)) + total
    budget = Decimal(str(s.budget))
    if after <= budget:
        return None
    over = after - budget
    line = (
        f"⚠️ Presupuesto de {MONTHS[s.month.month - 1]}: con esta compra llevarías "
        f"{format_euros(float(after))} € de {format_euros(float(budget))} € "
        f"({format_euros(float(over))} € de más)."
    )
    return line, over


def format_status(s: BudgetStatus) -> str:
    """The reply, as code writes it: money is not left to the model's retelling."""
    text = _format_totals(s)
    rows = category_rows(s)
    if not rows:
        return text
    return f"{text}\nEn qué: {' · '.join(format_row(*row) for row in rows)}."


def category_rows(s: BudgetStatus) -> list[tuple[str, float, float | None]]:
    """(category, spent, its budget or None), biggest first; a budget with nothing spent too."""
    names = s.by_category.keys() | s.category_budgets.keys()
    rows = [(name, s.by_category.get(name, 0.0), s.category_budgets.get(name)) for name in names]
    return sorted(rows, key=lambda row: (-row[1], row[0]))


def format_row(name: str, spent: float, budget: float | None) -> str:
    text = f"{name} {format_euros(spent)} €"
    if budget is None:
        return text
    return f"{text} de {format_euros(budget)} €" + (" ⚠️" if spent > budget else "")


def _format_totals(s: BudgetStatus) -> str:
    name = MONTHS[s.month.month - 1].capitalize()
    spent = f"{format_euros(s.spent)} €"
    if s.budget is None or s.remaining is None:
        return (
            f"{name}: llevas {spent} gastados y no hay presupuesto. "
            "Dime cuánto quieres gastar, por ejemplo «el presupuesto es 400 €»."
        )
    head = f"💶 {name}: llevas {spent} de {format_euros(s.budget)} €"
    if s.status == "over":
        return f"{head}. ⚠️ Te has pasado {format_euros(-s.remaining)} €."
    head += f" (te quedan {format_euros(s.remaining)} €"
    head += f", {s.days_left} días)." if s.days_left else ")."
    if s.forecast is None:
        return f"{head} Aún es pronto para prever el final de mes."
    if s.status == "at_risk":
        over = format_euros(s.forecast - s.budget)
        return f"{head} ⚠️ A este ritmo acabarás en {format_euros(s.forecast)} €, {over} € de más."
    return f"{head} A este ritmo acabarás en {format_euros(s.forecast)} €: dentro del presupuesto."
