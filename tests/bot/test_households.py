import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.bot.households import household_for
from homeops.db import Household, Member
from homeops.tools.members import SetMemberProfileArgs, set_member_profile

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


def test_joining_never_takes_over_a_member_added_in_chat(session: Session) -> None:
    hid = household_for(session, user_id=111, chat_id=111, name="Luis")
    session.add(Member(household_id=hid, name="Ana", allergies=["frutos secos"]))  # the daughter
    session.flush()

    household_for(session, user_id=222, chat_id=222, name="Ana")  # her mother joins

    members = session.scalars(select(Member).where(Member.household_id == hid)).all()
    assert sorted((m.name, m.telegram_user_id or 0, m.allergies) for m in members) == [
        ("Ana", 0, ["frutos secos"]),  # the daughter keeps her own row and allergy
        ("Ana 2", 222, []),  # a name chat can tell apart
        ("Luis", 111, []),
    ]
    # Each one can be updated by name: no «¿cuál de las dos Ana?» dead end
    mother = set_member_profile(
        session, hid, SetMemberProfileArgs(name="Ana 2", add_allergies=["marisco"])
    )
    daughter = set_member_profile(
        session, hid, SetMemberProfileArgs(name="Ana", add_dislikes=["brócoli"])
    )
    assert mother.member is not None and mother.member.allergies == ["marisco"]
    assert daughter.member is not None and daughter.member.allergies == ["frutos secos"]
