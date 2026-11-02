"""Member profile tools: diet, allergies, dislikes and nutrition targets.

Same conventions as `tools/pantry.py`: each tool takes a session, the
household id and a Pydantic arguments model whose docstrings are written for
the LLM. Tools only `flush()`: the caller owns the transaction.
"""

from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db.models import Member
from homeops.tools.allergens import same_allergy
from homeops.tools.matching import contains, matches, normalise, same_name

# ----------------------------------------------------------------- arguments

_Words = list[str]


class GetMemberProfilesArgs(BaseModel):
    """List the family members with their diet, allergies, dislikes and nutrition targets."""


class SetMemberProfileArgs(BaseModel):
    """Save what the user says about one family member's food: diet, allergies, dislikes, targets.

    Only fill the fields the user talks about; everything else stays as it was.
    """

    name: str = Field(min_length=1, max_length=100, description="The family member's name")
    diet: str | None = Field(
        default=None,
        max_length=50,
        description="Only if the user names a diet, e.g. 'vegetariano', 'vegano', 'sin gluten'",
    )
    add_allergies: _Words = Field(
        default_factory=list, description="New allergies or intolerances, e.g. ['frutos secos']"
    )
    remove_allergies: _Words = Field(
        default_factory=list, description="Allergies the user says are no longer true"
    )
    add_dislikes: _Words = Field(
        default_factory=list, description="Foods they do not like, e.g. ['brócoli']"
    )
    remove_dislikes: _Words = Field(
        default_factory=list, description="Foods they now like after all"
    )
    kcal: int | None = Field(default=None, ge=500, le=6000, description="Daily calorie target")
    protein_g: int | None = Field(
        default=None, ge=10, le=400, description="Daily protein target in grams"
    )


# ------------------------------------------------------------------- results


class MemberView(BaseModel):
    name: str
    diet: str | None
    allergies: list[str]
    dislikes: list[str]
    kcal: int | None = None
    protein_g: int | None = None


class SetProfileResult(BaseModel):
    status: Literal["updated", "created", "ambiguous"]
    member: MemberView | None = None
    candidates: list[str] = Field(default_factory=list, description="Names to ask the user about")


# ------------------------------------------------------------------- helpers


def _view(member: Member) -> MemberView:
    targets = member.macro_targets or {}
    return MemberView(
        name=member.name,
        diet=member.diet,
        allergies=list(member.allergies or []),
        dislikes=list(member.dislikes or []),
        kcal=targets.get("kcal"),
        protein_g=targets.get("protein_g"),
    )


def _members(session: Session, household_id: int) -> list[Member]:
    return list(
        session.scalars(
            select(Member).where(Member.household_id == household_id).order_by(Member.id)
        )
    )


def _edit(current: list[str], add: list[str], remove: list[str]) -> list[str]:
    """`current` plus `add` minus `remove`, lower-case, no duplicates (accents, plurals ignored)."""
    kept: list[str] = []
    for word in [*current, *add]:
        word = " ".join(word.lower().split())[:50]  # the columns are String(50)
        if normalise(word) and not any(same_name(word, w) for w in [*remove, *kept]):
            kept.append(word)
    return kept


# --------------------------------------------------------------------- tools


def get_member_profiles(
    session: Session, household_id: int, args: GetMemberProfilesArgs | None = None
) -> list[MemberView]:
    return [_view(m) for m in _members(session, household_id)]


def set_member_profile(
    session: Session, household_id: int, args: SetMemberProfileArgs
) -> SetProfileResult:
    """Update the member the name points to; an unknown name adds a new member (e.g. a child)."""
    found = [m for m in _members(session, household_id) if matches(args.name, m.name)]
    exact = [m for m in found if same_name(args.name, m.name)]
    # «Ana» is exactly Ana, but also inside «Ana 2»: guessing is fine for adding an allergy,
    # never for removing one the other Ana also has, in any words (she could be a child)
    wider = [
        m
        for m in found
        if m not in exact
        and contains(m.name, args.name)
        and any(same_allergy(a, r) for a in m.allergies or [] for r in args.remove_allergies)
    ]
    if len(exact) == 1 and not wider:
        found = exact
    if len(found) > 1:
        return SetProfileResult(status="ambiguous", candidates=[m.name for m in found])

    status: Literal["updated", "created"] = "updated"
    if found:
        member = found[0]
    else:
        status = "created"
        name = " ".join(args.name.split())
        member = Member(household_id=household_id, name=name[:1].upper() + name[1:])
        session.add(member)

    if args.diet is not None:
        member.diet = args.diet.strip().lower() or None
    # New lists / dicts, not in-place edits, so SQLAlchemy sees the change
    member.allergies = _edit(member.allergies or [], args.add_allergies, args.remove_allergies)
    member.dislikes = _edit(member.dislikes or [], args.add_dislikes, args.remove_dislikes)
    targets = dict(member.macro_targets or {})
    if args.kcal is not None:
        targets["kcal"] = args.kcal
    if args.protein_g is not None:
        targets["protein_g"] = args.protein_g
    member.macro_targets = targets or None
    session.flush()
    return SetProfileResult(status=status, member=_view(member))
