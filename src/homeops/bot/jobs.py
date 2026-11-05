"""Proactive messages: what the bot sends on a clock, with nobody asking.

- every day 09:00: what expires in the next 2 days (nothing sent if nothing does)
- Sunday 10:00: a meal plan for the week and its priced cart, with ✅ / ❌
- Sunday 20:00: how the month's budget is going

They run inside the bot (python-telegram-bot's JobQueue, APScheduler underneath) and
write to the household's chat, in the same conversation as its messages, so the cart's
buttons and «sí» / «no» work as if the family had asked.
"""

import asyncio
import logging
from datetime import time
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.bot import messages as msg
from homeops.bot.app import Context, Deps, _cart_buttons, _deps, thread_for
from homeops.config import get_settings
from homeops.db.models import Household
from homeops.tools.finance import budget_status, format_status
from homeops.tools.pantry import GetExpiringArgs, get_expiring

logger = logging.getLogger(__name__)

# shortcut: one clock for every household (all default to Europe/Madrid);
# schedule per Household.timezone if homes in other timezones appear.
TZ = ZoneInfo("Europe/Madrid")
EXPIRY_DAYS = 2
STALE_DAYS = 3  # food expired longer ago than this is not repeated every morning
# A run missed while the laptop slept still goes out on waking, up to this late
# (APScheduler's default is 1 second); several missed runs are sent once.
LATE_OK = {"misfire_grace_time": 3 * 3600}
SUNDAY = 0  # python-telegram-bot counts 0-6 from Sunday
PLAN_ASK = "planifica la semana"
CART_ASK = "prepara la compra"


def _homes(session: Session) -> list[tuple[int, int]]:
    """(household id, Telegram chat id) of every household with a chat."""
    rows = session.execute(
        select(Household.id, Household.telegram_chat_id).where(
            Household.telegram_chat_id.is_not(None)
        )
    )
    return [(hid, chat) for hid, chat in rows if chat is not None]


async def _send(context: Context, chat: int, text: str) -> None:
    for piece in msg.split_message(text):
        await context.bot.send_message(chat, piece)


async def expiry_alert(context: Context) -> None:
    deps = _deps(context)

    def texts() -> list[tuple[int, str]]:
        with deps.sessions() as session:
            found = [
                (chat, [i for i in items if (i.days_left or 0) >= -STALE_DAYS])
                for hid, chat in _homes(session)
                for items in [get_expiring(session, hid, GetExpiringArgs(days=EXPIRY_DAYS))]
            ]
            return [
                (chat, msg.format_expiring(items, EXPIRY_DAYS)) for chat, items in found if items
            ]

    for chat, text in await asyncio.to_thread(texts):
        await _send(context, chat, text)


async def budget_digest(context: Context) -> None:
    deps = _deps(context)

    def texts() -> list[tuple[int, str]]:
        out = []
        with deps.sessions() as session:
            for hid, chat in _homes(session):
                status = budget_status(session, hid)
                if status.budget is not None or status.spent:  # nothing to tell otherwise
                    out.append((chat, f"{msg.WEEKLY_DIGEST}\n{format_status(status)}"))
        return out

    for chat, text in await asyncio.to_thread(texts):
        await _send(context, chat, text)


async def sunday_plan(context: Context) -> None:
    deps = _deps(context)

    def homes() -> list[tuple[int, int]]:
        with deps.sessions() as session:
            return _homes(session)

    for hid, chat in await asyncio.to_thread(homes):
        try:
            async with deps.chat_lock:  # messages that arrive meanwhile wait (see Deps)
                await _propose(context, deps, hid, chat)
        except Exception:  # one household failing (Ollama off) must not stop the others
            logger.exception("sunday plan failed for household %s", hid)


async def _propose(context: Context, deps: Deps, hid: int, chat: int) -> None:
    thread = thread_for(chat)
    busy = await asyncio.to_thread(deps.agent.pending, thread) is not None
    if not busy and deps.carts is not None:
        busy = await asyncio.to_thread(deps.carts.pending_cart, thread) is not None
    if busy:  # don't replace a receipt or cart the family is still answering
        return
    plan = await asyncio.to_thread(deps.agent.chat, thread, hid, PLAN_ASK)
    await _send(context, chat, f"{msg.SUNDAY_PLAN}\n\n{plan.reply or msg.NO_REPLY}")
    if deps.carts is None:
        return
    turn = await asyncio.to_thread(deps.agent.chat, thread, hid, CART_ASK)
    cart = turn.cart_after if turn.cart_changed else None
    buttons = _cart_buttons(cart) if cart is not None else None
    shown = await context.bot.send_message(chat, turn.reply or msg.NO_REPLY, reply_markup=buttons)
    if cart is not None:  # the buttons belong to this message
        moved = cart.model_copy(update={"message_id": shown.message_id})
        await asyncio.to_thread(deps.carts.set_cart, thread, moved)


def schedule(app: Any) -> None:
    jobs = app.job_queue
    assert jobs is not None, "install python-telegram-bot[job-queue]"
    for job, at, days in [
        (expiry_alert, time(9, 0, tzinfo=TZ), tuple(range(7))),
        (sunday_plan, time(10, 0, tzinfo=TZ), (SUNDAY,)),
        (budget_digest, time(20, 0, tzinfo=TZ), (SUNDAY,)),
    ]:
        jobs.run_daily(job, at, days=days, name=job.__name__, job_kwargs=LATE_OK)
        if get_settings().homeops_jobs_now:  # try them out: all three 10 s after start
            jobs.run_once(job, 10, name=f"{job.__name__}_now")
