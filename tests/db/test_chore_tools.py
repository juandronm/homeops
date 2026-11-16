"""Recurring home tasks: plain code over real Postgres."""

from datetime import date

import pytest
from sqlalchemy.orm import Session

from homeops.db import Household
from homeops.tools.chores import (
    AddChoreArgs,
    ChoreDoneArgs,
    RemoveChoreArgs,
    add_chore,
    chore_done,
    due_chores,
    list_chores,
    remove_chore,
)

pytestmark = pytest.mark.db

TODAY = date(2026, 11, 16)


@pytest.fixture
def hid(session: Session) -> int:
    household = Household(name="Casa")
    session.add(household)
    session.flush()
    return household.id


def add(session: Session, hid: int, name: str, every: int, period: str, **kw: object) -> None:
    args = AddChoreArgs.model_validate({"name": name, "every": every, "period": period, **kw})
    add_chore(session, hid, args, TODAY)


def test_a_new_task_is_first_due_one_interval_from_today(session: Session, hid: int) -> None:
    add(session, hid, "cambiar el filtro de la campana", 3, "meses")
    add(session, hid, "regar las plantas", 1, "semanas")

    chores = list_chores(session, hid, today=TODAY)
    assert [(c.name, c.every_days, c.next_due) for c in chores] == [
        ("Regar las plantas", 7, date(2026, 11, 23)),  # soonest first
        ("Cambiar el filtro de la campana", 90, date(2027, 2, 14)),
    ]


def test_saying_it_again_changes_the_interval_not_the_list(session: Session, hid: int) -> None:
    add(session, hid, "limpiar la nevera", 1, "meses")
    result = add_chore(
        session,
        hid,
        AddChoreArgs(name="Limpiar la nevera", every=2, period="semanas", first_due=TODAY),
        TODAY,
    )

    assert result.status == "updated"
    assert [(c.every_days, c.next_due) for c in list_chores(session, hid, today=TODAY)] == [
        (14, TODAY)
    ]


def test_done_moves_it_one_interval_from_today(session: Session, hid: int) -> None:
    add(session, hid, "limpiar la nevera", 1, "meses", first_due=date(2026, 11, 10))

    result = chore_done(session, hid, ChoreDoneArgs(name="nevera"), TODAY)

    assert result.status == "done"
    assert result.chore is not None
    assert result.chore.next_due == date(2026, 12, 16)  # from today, not from the missed date


def test_unknown_and_ambiguous_names_change_nothing(session: Session, hid: int) -> None:
    add(session, hid, "limpiar la nevera", 1, "meses")
    add(session, hid, "limpiar el horno", 2, "meses")

    assert chore_done(session, hid, ChoreDoneArgs(name="purgar radiadores"), TODAY).status == (
        "not_found"
    )
    ambiguous = remove_chore(session, hid, RemoveChoreArgs(name="limpiar"), TODAY)
    assert ambiguous.status == "ambiguous"
    assert sorted(ambiguous.candidates) == ["Limpiar el horno", "Limpiar la nevera"]
    assert len(list_chores(session, hid, today=TODAY)) == 2


def test_remove(session: Session, hid: int) -> None:
    add(session, hid, "limpiar el horno", 2, "meses")

    assert remove_chore(session, hid, RemoveChoreArgs(name="horno"), TODAY).status == "removed"
    assert list_chores(session, hid, today=TODAY) == []


def test_due_today_and_overdue_are_due_tomorrow_is_not(session: Session, hid: int) -> None:
    add(session, hid, "regar", 1, "semanas", first_due=TODAY)
    add(session, hid, "purgar radiadores", 1, "años", first_due=date(2026, 11, 1))
    add(session, hid, "limpiar el horno", 2, "meses", first_due=date(2026, 11, 17))

    assert [c.name for c in due_chores(session, hid, TODAY)] == ["Purgar radiadores", "Regar"]
