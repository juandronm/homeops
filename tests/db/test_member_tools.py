import pytest
from sqlalchemy.orm import Session

from homeops.db import Household, Member
from homeops.tools.members import (
    SetMemberProfileArgs,
    get_member_profiles,
    set_member_profile,
)

pytestmark = pytest.mark.db


@pytest.fixture
def hid(session: Session) -> int:
    household = Household(name="Casa")
    session.add(household)
    session.flush()
    session.add(Member(household_id=household.id, name="Ana García", telegram_user_id=1))
    session.flush()
    return household.id


def test_first_name_updates_the_existing_member(session: Session, hid: int) -> None:
    result = set_member_profile(
        session,
        hid,
        SetMemberProfileArgs(
            name="ana", diet="Vegetariana", add_allergies=["Frutos secos"], kcal=1800
        ),
    )

    assert result.status == "updated"
    assert result.member is not None
    assert result.member.name == "Ana García"
    assert result.member.diet == "vegetariana"
    assert result.member.allergies == ["frutos secos"]
    assert result.member.kcal == 1800


def test_unknown_name_adds_a_member(session: Session, hid: int) -> None:
    result = set_member_profile(
        session, hid, SetMemberProfileArgs(name="lucas", add_dislikes=["brócoli"])
    )

    assert result.status == "created"
    assert [m.name for m in get_member_profiles(session, hid)] == ["Ana García", "Lucas"]
    assert get_member_profiles(session, hid)[1].dislikes == ["brócoli"]


def test_ambiguous_name_asks(session: Session, hid: int) -> None:
    session.add(Member(household_id=hid, name="Ana López"))
    session.flush()

    result = set_member_profile(session, hid, SetMemberProfileArgs(name="Ana"))

    assert result.status == "ambiguous"
    assert result.candidates == ["Ana García", "Ana López"]


def test_removing_an_allergy_never_guesses_which_ana(session: Session, hid: int) -> None:
    session.add_all(
        [
            Member(household_id=hid, name="Ana", allergies=["frutos secos"]),  # the daughter
            Member(household_id=hid, name="Ana 2", allergies=["frutos secos"]),  # the mother
        ]
    )
    session.flush()
    remove = ["frutos secos"]

    bare = set_member_profile(
        session, hid, SetMemberProfileArgs(name="Ana", remove_allergies=remove)
    )
    assert bare.status == "ambiguous"
    assert sorted(bare.candidates) == ["Ana", "Ana 2", "Ana García"]

    named = set_member_profile(
        session, hid, SetMemberProfileArgs(name="Ana 2", remove_allergies=remove)
    )
    assert named.member is not None and (named.member.name, named.member.allergies) == ("Ana 2", [])
    # Adding still picks the exact name: an extra allergy is the safe mistake
    added = set_member_profile(
        session, hid, SetMemberProfileArgs(name="Ana", add_allergies=["soja"])
    )
    assert added.member is not None and added.member.name == "Ana"
    profiles = {m.name: m.allergies for m in get_member_profiles(session, hid)}
    assert profiles["Ana"] == ["frutos secos", "soja"]  # the daughter kept hers

    # Only she has soy, so «Ana» can lose it: no dead end for the shorter name
    fixed = set_member_profile(
        session, hid, SetMemberProfileArgs(name="Ana", remove_allergies=["soja"])
    )
    assert fixed.member is not None and (fixed.member.name, fixed.member.allergies) == (
        "Ana",
        ["frutos secos"],
    )


def test_the_same_allergy_in_other_words_still_blocks_a_guess(session: Session, hid: int) -> None:
    session.add_all(
        [
            Member(household_id=hid, name="Ana", allergies=["frutos secos"]),  # the daughter
            Member(household_id=hid, name="Ana 2", allergies=["nueces"]),  # the mother
        ]
    )
    session.flush()

    result = set_member_profile(
        session, hid, SetMemberProfileArgs(name="Ana", remove_allergies=["frutos secos"])
    )

    assert result.status == "ambiguous"
    assert {m.name: m.allergies for m in get_member_profiles(session, hid)}["Ana"] == [
        "frutos secos"
    ]


def test_lists_skip_duplicates_and_drop_removed(session: Session, hid: int) -> None:
    args = SetMemberProfileArgs(name="Ana", add_allergies=["gluten", "huevo"])
    set_member_profile(session, hid, args)
    args = SetMemberProfileArgs(
        name="Ana", add_allergies=["Huevos", "marisco"], remove_allergies=["gluten"]
    )
    result = set_member_profile(session, hid, args)

    assert result.member is not None
    assert result.member.allergies == ["huevo", "marisco"]


def test_fields_not_mentioned_stay(session: Session, hid: int) -> None:
    set_member_profile(session, hid, SetMemberProfileArgs(name="Ana", diet="vegana", kcal=2000))
    result = set_member_profile(session, hid, SetMemberProfileArgs(name="Ana", protein_g=90))

    assert result.member is not None
    assert (result.member.diet, result.member.kcal, result.member.protein_g) == ("vegana", 2000, 90)
