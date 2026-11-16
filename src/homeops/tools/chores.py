"""Recurring home tasks: «cambiar el filtro de la campana cada 3 meses».

Same conventions as `tools/members.py`: each tool takes a session, the household
id and a Pydantic arguments model whose docstrings are written for the LLM.
Tools only `flush()`: the caller owns the transaction. A task comes back
`every_days` after the day it was last done, not on fixed weekdays.
"""

from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db.models import Chore
from homeops.tools.matching import matches, normalise, same_name

Period = Literal["días", "semanas", "meses", "años"]
# shortcut: a month is 30 days and a year 365, so «cada mes» drifts a day or two a month;
# use calendar months if anyone needs «el día 1 de cada mes»
PERIOD_DAYS: dict[str, int] = {"días": 1, "semanas": 7, "meses": 30, "años": 365}

# ----------------------------------------------------------------- arguments


class AddChoreArgs(BaseModel):
    """Save a recurring home task, or change how often an existing one repeats."""

    name: str = Field(
        min_length=1, max_length=200, description="The task, e.g. 'cambiar el filtro de la campana'"
    )
    every: int = Field(ge=1, le=365, description="How many periods between two times, e.g. 3")
    period: Period = Field(description="The period of `every`, e.g. 'meses' for every 3 months")
    first_due: date | None = Field(
        default=None, description="Only if the user says when it is next due"
    )


class ChoreDoneArgs(BaseModel):
    """The user did a recurring task: it is due again one interval from today."""

    name: str = Field(min_length=1, max_length=200, description="The task the user did")


class RemoveChoreArgs(BaseModel):
    """Stop reminding about a recurring task."""

    name: str = Field(min_length=1, max_length=200, description="The task to remove")


class ListChoresArgs(BaseModel):
    """List the household's recurring tasks, the soonest due first."""


# ------------------------------------------------------------------- results


class ChoreView(BaseModel):
    name: str
    every_days: int
    next_due: date
    days_left: int


class ChoreResult(BaseModel):
    status: Literal["added", "updated", "done", "removed", "not_found", "ambiguous"]
    chore: ChoreView | None = None
    candidates: list[str] = Field(default_factory=list, description="Names to ask the user about")


# ------------------------------------------------------------------- helpers


def _view(chore: Chore, today: date) -> ChoreView:
    return ChoreView(
        name=chore.name,
        every_days=chore.every_days,
        next_due=chore.next_due,
        days_left=(chore.next_due - today).days,
    )


def _chores(session: Session, household_id: int) -> list[Chore]:
    return list(
        session.scalars(
            select(Chore)
            .where(Chore.household_id == household_id)
            .order_by(Chore.next_due, Chore.id)
        )
    )


def _find(session: Session, household_id: int, name: str) -> Chore | ChoreResult:
    """The one task `name` points to, or a not_found / ambiguous result."""
    found = [c for c in _chores(session, household_id) if matches(name, c.name)]
    exact = [c for c in found if same_name(name, c.name)]
    if len(exact) == 1:
        return exact[0]
    if len(found) == 1:
        return found[0]
    if found:
        return ChoreResult(status="ambiguous", candidates=[c.name for c in found])
    return ChoreResult(status="not_found")


# --------------------------------------------------------------------- tools


def add_chore(
    session: Session, household_id: int, args: AddChoreArgs, today: date | None = None
) -> ChoreResult:
    today = today or date.today()
    every_days = args.every * PERIOD_DAYS[args.period]
    name = " ".join(args.name.split())
    if not normalise(name):
        return ChoreResult(status="not_found")
    same = [c for c in _chores(session, household_id) if same_name(name, c.name)]
    status: Literal["added", "updated"]
    if same:
        chore, status = same[0], "updated"
        chore.every_days = every_days
        if args.first_due is not None:
            chore.next_due = args.first_due
    else:
        due = args.first_due or today + timedelta(days=every_days)
        chore = Chore(
            household_id=household_id,
            name=name[:1].upper() + name[1:],
            every_days=every_days,
            next_due=due,
        )
        session.add(chore)
        status = "added"
    session.flush()
    return ChoreResult(status=status, chore=_view(chore, today))


def chore_done(
    session: Session, household_id: int, args: ChoreDoneArgs, today: date | None = None
) -> ChoreResult:
    today = today or date.today()
    chore = _find(session, household_id, args.name)
    if isinstance(chore, ChoreResult):
        return chore
    chore.next_due = today + timedelta(days=chore.every_days)
    session.flush()
    return ChoreResult(status="done", chore=_view(chore, today))


def remove_chore(
    session: Session, household_id: int, args: RemoveChoreArgs, today: date | None = None
) -> ChoreResult:
    today = today or date.today()
    chore = _find(session, household_id, args.name)
    if isinstance(chore, ChoreResult):
        return chore
    view = _view(chore, today)
    session.delete(chore)
    session.flush()
    return ChoreResult(status="removed", chore=view)


def list_chores(
    session: Session,
    household_id: int,
    args: ListChoresArgs | None = None,
    today: date | None = None,
) -> list[ChoreView]:
    today = today or date.today()
    return [_view(c, today) for c in _chores(session, household_id)]


def due_chores(session: Session, household_id: int, today: date | None = None) -> list[ChoreView]:
    """Tasks due today or overdue: what the daily reminder sends."""
    return [c for c in list_chores(session, household_id, today=today) if c.days_left <= 0]


# ------------------------------------------------------------------ wording


def format_every(days: int) -> str:
    """90 -> «cada 3 meses», 7 -> «cada semana», 10 -> «cada 10 días»."""
    one = {"años": "año", "meses": "mes", "semanas": "semana", "días": "día"}
    period = next(p for p in one if days % PERIOD_DAYS[p] == 0)  # «días» always divides
    n = days // PERIOD_DAYS[period]
    return f"cada {one[period]}" if n == 1 else f"cada {n} {period}"


def format_due(chore: ChoreView) -> str:
    if chore.days_left == 0:
        return "toca hoy"
    if chore.days_left < 0:
        return f"tocaba el {chore.next_due:%d/%m}"
    if chore.days_left == 1:
        return "toca mañana"
    return f"toca el {chore.next_due:%d/%m}"


def format_chores(chores: list[ChoreView]) -> str:
    if not chores:
        return "🔧 No hay tareas de casa guardadas."
    lines = [f"• {c.name} — {format_every(c.every_days)} · {format_due(c)}" for c in chores]
    return "🔧 Tareas de casa:\n" + "\n".join(lines)
