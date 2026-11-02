"""Which household a Telegram user belongs to.

One bot serves one home: every allowed user (see TELEGRAM_ALLOWED_USERS)
joins the same household, created the first time anyone talks to the bot.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db.models import Household, Member
from homeops.tools.matching import same_name

DEFAULT_NAME = "Casa"


def household_for(session: Session, *, user_id: int, chat_id: int, name: str) -> int:
    """The household id for this Telegram user, linking them on first contact."""
    member = session.scalars(select(Member).where(Member.telegram_user_id == user_id)).first()
    if member is not None:
        return member.household_id

    household = session.scalars(
        select(Household).where(Household.telegram_chat_id.is_not(None)).order_by(Household.id)
    ).first()
    if household is None:
        # The first chat is where the household gets its reminders later on
        household = Household(name=DEFAULT_NAME, telegram_chat_id=chat_id)
        session.add(household)
        session.flush()
    # «Ana es alérgica a…» may have added her already, without Telegram: link that member
    first_name = name.split()[0] if name.split() else name
    unlinked = session.scalars(
        select(Member).where(Member.household_id == household.id, Member.telegram_user_id.is_(None))
    ).all()
    same = [m for m in unlinked if same_name(m.name, name) or same_name(m.name, first_name)]
    if len(same) == 1:
        same[0].telegram_user_id = user_id
    else:
        session.add(Member(household_id=household.id, name=name[:100], telegram_user_id=user_id))
    session.flush()
    return household.id
