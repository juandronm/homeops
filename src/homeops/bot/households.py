"""Which household a Telegram user belongs to.

One bot serves one home: every allowed user (see TELEGRAM_ALLOWED_USERS)
joins the same household, created the first time anyone talks to the bot.
Once someone writes in a Telegram group, that group is the household's chat:
reminders and the Sunday plan go there instead of a private chat.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db.models import Household, Member
from homeops.tools.matching import same_name

DEFAULT_NAME = "Casa"


def _private(chat_id: int | None) -> bool:
    """A private chat (or none yet), which a group may replace: Telegram group ids are negative.

    The first group keeps the reminders: mentioning the bot in a test or friends' group
    must not send the family's budget there. Only /start there moves them (`claim`).
    A new id for the same group is `move_chat`.
    """
    return chat_id is None or chat_id > 0


def household_for(
    session: Session,
    *,
    user_id: int,
    chat_id: int,
    name: str,
    group: bool = False,
    claim: bool = False,
) -> tuple[int, str]:
    """(household id, member name) for this Telegram user, linking them on first contact.

    `group`: the message came from a group chat, which becomes the household's chat if
    it has none yet. `claim`: /start in a group, which takes the reminders from any chat.
    """
    member = session.scalars(select(Member).where(Member.telegram_user_id == user_id)).first()
    if member is not None:
        home = session.get_one(Household, member.household_id)
        if group and (claim or _private(home.telegram_chat_id)):
            home.telegram_chat_id = chat_id
            session.flush()
        return home.id, member.name

    household = session.scalars(
        select(Household).where(Household.telegram_chat_id.is_not(None)).order_by(Household.id)
    ).first()
    if household is None:
        # The first chat is where the household gets its reminders later on
        household = Household(name=DEFAULT_NAME, telegram_chat_id=chat_id)
        session.add(household)
        session.flush()
    elif group and (claim or _private(household.telegram_chat_id)):
        household.telegram_chat_id = chat_id
    # Always a new row, even if a member added in chat has the same name: a mother and her
    # daughter can both be Ana, and linking the wrong one could later delete a child's allergy.
    # A taken name gets a number («Ana 2»), so chat can still tell the two apart.
    taken = session.scalars(select(Member.name).where(Member.household_id == household.id)).all()
    unique, n = name[:96], 1
    while any(same_name(unique, t) for t in taken):
        n += 1
        unique = f"{name[:96]} {n}"
    session.add(Member(household_id=household.id, name=unique, telegram_user_id=user_id))
    session.flush()
    return household.id, unique


def move_chat(session: Session, *, old: int, new: int) -> None:
    """Telegram gave the group a new id (it became a supergroup): keep the reminders there."""
    household = session.scalars(select(Household).where(Household.telegram_chat_id == old)).first()
    if household is not None:
        household.telegram_chat_id = new
        session.flush()
