"""Budget tools: set a month's spending limit, and how the month is going.

Plain arithmetic over `expenses` (confirmed receipts) and `budgets`. Only the
whole-month budget for now; per-category budgets wait for categorisation.
"""

import calendar
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import func, select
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


class SetBudgetArgs(BaseModel):
    """Set how much the household wants to spend in a month (the whole month)."""

    amount: float = Field(gt=0, le=100_000, description="Euros, as the user said it")
    month: int | None = Field(
        default=None, ge=1, le=12, description="1-12, only if the user named a month"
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
            Budget.household_id == household_id, Budget.month == month, Budget.category.is_(None)
        )
    )
    if budget is None:
        session.add(Budget(household_id=household_id, month=month, amount=amount))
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
    spent: Decimal = session.scalar(
        select(func.sum(Expense.amount)).where(
            Expense.household_id == household_id,
            Expense.spent_on >= month,
            Expense.spent_on <= end,
        )
    ) or Decimal(0)
    limit = session.scalar(
        select(Budget.amount).where(
            Budget.household_id == household_id, Budget.month == month, Budget.category.is_(None)
        )
    )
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
