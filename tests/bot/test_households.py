import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.bot.households import household_for
from homeops.db import Household, Member

pytestmark = pytest.mark.db


def test_first_user_creates_the_household_and_others_join_it(session: Session) -> None:
    session.add(Household(name="Demo"))  # households without a Telegram chat are ignored
    session.flush()

    first = household_for(session, user_id=111, chat_id=111, name="Ana")
    again = household_for(session, user_id=111, chat_id=111, name="Ana")
    partner = household_for(session, user_id=222, chat_id=222, name="Luis")

    assert first == again == partner
    household = session.get(Household, first)
    assert household is not None
    assert (household.name, household.telegram_chat_id) == ("Casa", 111)
    members = session.scalars(select(Member).where(Member.household_id == first)).all()
    assert sorted((m.name, m.telegram_user_id) for m in members) == [("Ana", 111), ("Luis", 222)]


def test_a_member_added_in_chat_is_linked_when_they_join(session: Session) -> None:
    hid = household_for(session, user_id=111, chat_id=111, name="Luis")
    session.add(Member(household_id=hid, name="Ana", allergies=["frutos secos"]))
    session.add(Member(household_id=hid, name="Lucas"))  # a child without Telegram
    session.flush()

    assert household_for(session, user_id=222, chat_id=222, name="Ana López") == hid

    members = session.scalars(select(Member).where(Member.household_id == hid)).all()
    assert sorted((m.name, m.telegram_user_id) for m in members) == [
        ("Ana", 222),  # the same row: her allergy stays with her
        ("Lucas", None),
        ("Luis", 111),
    ]


def test_two_possible_members_means_a_new_one(session: Session) -> None:
    hid = household_for(session, user_id=111, chat_id=111, name="Luis")
    # Mother and daughter, both Ana: guessing could put one's allergies on the other
    session.add_all([Member(household_id=hid, name="Ana"), Member(household_id=hid, name="Ana")])
    session.flush()

    household_for(session, user_id=222, chat_id=222, name="Ana López")

    linked = session.scalars(select(Member).where(Member.telegram_user_id == 222)).one()
    assert linked.name == "Ana López"
