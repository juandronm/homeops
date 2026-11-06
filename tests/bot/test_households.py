import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.bot.households import household_for, move_chat
from homeops.db import Household, Member
from homeops.tools.members import SetMemberProfileArgs, set_member_profile

pytestmark = pytest.mark.db


def test_first_user_creates_the_household_and_others_join_it(session: Session) -> None:
    session.add(Household(name="Demo"))  # households without a Telegram chat are ignored
    session.flush()

    first, ana = household_for(session, user_id=111, chat_id=111, name="Ana")
    again, _ = household_for(session, user_id=111, chat_id=111, name="Ana")
    partner, luis = household_for(session, user_id=222, chat_id=222, name="Luis")

    assert first == again == partner
    assert (ana, luis) == ("Ana", "Luis")
    household = session.get(Household, first)
    assert household is not None
    assert (household.name, household.telegram_chat_id) == ("Casa", 111)
    members = session.scalars(select(Member).where(Member.household_id == first)).all()
    assert sorted((m.name, m.telegram_user_id) for m in members) == [("Ana", 111), ("Luis", 222)]


def test_joining_never_takes_over_a_member_added_in_chat(session: Session) -> None:
    hid, _ = household_for(session, user_id=111, chat_id=111, name="Luis")
    session.add(Member(household_id=hid, name="Ana", allergies=["frutos secos"]))  # the daughter
    session.flush()

    _, called = household_for(session, user_id=222, chat_id=222, name="Ana")  # her mother joins
    assert called == "Ana 2"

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


GROUP = -100123


def _chat(session: Session, hid: int) -> int | None:
    household = session.get(Household, hid)
    assert household is not None
    return household.telegram_chat_id


def test_a_group_becomes_the_household_chat_and_keeps_it(session: Session) -> None:
    hid, _ = household_for(session, user_id=111, chat_id=111, name="Ana")  # private first

    same, _ = household_for(session, user_id=111, chat_id=GROUP, name="Ana", group=True)
    assert same == hid and _chat(session, hid) == GROUP  # reminders now go to the group

    household_for(session, user_id=111, chat_id=111, name="Ana")  # private again
    assert _chat(session, hid) == GROUP  # a private chat never takes it back

    partner, luis = household_for(session, user_id=222, chat_id=GROUP, name="Luis", group=True)
    assert (partner, luis, _chat(session, hid)) == (hid, "Luis", GROUP)  # joins the same home

    household_for(session, user_id=111, chat_id=-200, name="Ana", group=True)  # a friends' group
    household_for(session, user_id=333, chat_id=-200, name="Eva", group=True)  # someone new there
    assert _chat(session, hid) == GROUP  # the family's budget never goes there


def test_start_in_a_group_takes_the_reminders_from_a_test_group(session: Session) -> None:
    hid, _ = household_for(session, user_id=111, chat_id=-200, name="Ana", group=True)  # a test

    household_for(session, user_id=111, chat_id=GROUP, name="Ana", group=True)  # just a mention
    assert _chat(session, hid) == -200
    household_for(session, user_id=111, chat_id=GROUP, name="Ana", group=True, claim=True)
    assert _chat(session, hid) == GROUP  # /start in the family's group


def test_first_contact_in_a_group_links_the_group(session: Session) -> None:
    hid, _ = household_for(session, user_id=111, chat_id=GROUP, name="Ana", group=True)
    assert _chat(session, hid) == GROUP


def test_a_group_that_becomes_a_supergroup_keeps_the_reminders(session: Session) -> None:
    hid, _ = household_for(session, user_id=111, chat_id=GROUP, name="Ana", group=True)

    move_chat(session, old=GROUP, new=GROUP - 1)
    move_chat(session, old=555, new=777)  # a chat no household uses: nothing happens

    assert _chat(session, hid) == GROUP - 1
