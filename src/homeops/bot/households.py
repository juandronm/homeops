"""Which household a Telegram user belongs to.

One bot serves one home: every allowed user (see TELEGRAM_ALLOWED_USERS)
joins the same household, created the first time anyone talks to the bot.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db.models import Household, Member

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
    session.add(Member(household_id=household.id, name=name[:100], telegram_user_id=user_id))
    session.flush()
    return household.id
