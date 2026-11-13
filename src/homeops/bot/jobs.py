"""Proactive messages: what the bot sends on a clock, with nobody asking.

- every day 09:00: what expires in the next 2 days (nothing sent if nothing does)
- Sunday 10:00: a meal plan for the week and its priced cart, with ✅ / ❌
- Sunday 20:00: how the month's budget is going
- every day 08:00: Mercadona prices synced into Postgres (sends nothing)
- every day 18:00: the staples bought on a rhythm that are (nearly) gone

A run missed while the bot was off goes out when it starts, up to 3 h late (`catch_up`).
Each household can turn a message off (/avisos) and set quiet hours (/silencio): a message
due inside them waits until they end.

They run inside the bot (python-telegram-bot's JobQueue, APScheduler underneath) and
write to the household's chat, in the same conversation as its messages, so the cart's
buttons and «sí» / «no» work as if the family had asked.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import date, datetime, time, timedelta
from functools import partial
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.bot import messages as msg
from homeops.bot.app import Context, Deps, _cart_buttons, _deps, thread_for
from homeops.config import get_settings
from homeops.db.models import Household, JobRun
from homeops.providers import mercadona
from homeops.tools.finance import budget_status, format_status
from homeops.tools.pantry import GetExpiringArgs, get_expiring
from homeops.tools.stock import low_stock

logger = logging.getLogger(__name__)

# shortcut: one clock for every household (all default to Europe/Madrid);
# schedule per Household.timezone if homes in other timezones appear.
TZ = ZoneInfo("Europe/Madrid")
EXPIRY_DAYS = 2
STALE_DAYS = 3  # food expired longer ago than this is not repeated every morning
# A run missed while the laptop slept still goes out on waking, up to this late
# (APScheduler's default is 1 second); several missed runs are sent once.
LATE = timedelta(hours=3)
LATE_OK = {"misfire_grace_time": int(LATE.total_seconds())}
SUNDAY = 0  # python-telegram-bot counts 0-6 from Sunday
PLAN_ASK = "planifica la semana"
CART_ASK = "prepara la compra"
Job = Callable[[Context], Awaitable[None]]


def _now() -> datetime:
    return datetime.now(TZ)


def quiet_end(now: datetime, start: int, end: int) -> datetime | None:
    """When the quiet hours `now` falls in end (start:00 to end:00, may cross midnight),
    or None outside them; start == end means no quiet hours."""
    inside = start <= now.hour < end if start <= end else now.hour >= start or now.hour < end
    if not inside:
        return None
    until = now.replace(hour=end, minute=0, second=0, microsecond=0)
    return until if until > now else until + timedelta(days=1)


def _homes(session: Session, job: Job) -> list[tuple[int, int, datetime | None]]:
    """(household id, chat id, end of its quiet hours or None) of every household
    with a chat that has not turned `job` off."""
    homes = session.scalars(select(Household).where(Household.telegram_chat_id.is_not(None)))
    now = _now()
    return [
        (h.id, h.telegram_chat_id, quiet_end(now, h.quiet_from, h.quiet_until))
        for h in homes
        if h.telegram_chat_id is not None and job.__name__ not in h.muted
    ]


async def _deliver(
    context: Context, wait: datetime | None, action: Callable[[], Awaitable[None]]
) -> None:
    """`action` now, or once the household's quiet hours end.

    shortcut: a held message lives only in the bot's memory, so a restart before then
    drops it; store it (like job_runs) if that matters.
    """
    if wait is None:
        await action()
        return

    async def held(_: Context) -> None:
        await action()

    assert context.job_queue is not None
    context.job_queue.run_once(held, wait, job_kwargs=LATE_OK)  # laptop asleep at the end
    logger.info("quiet hours: message held until %s", wait)


async def _send(context: Context, chat: int, text: str) -> None:
    for piece in msg.split_message(text):
        await context.bot.send_message(chat, piece)


async def expiry_alert(context: Context) -> None:
    deps = _deps(context)

    def texts() -> list[tuple[int, str, datetime | None]]:
        with deps.sessions() as session:
            found = [
                (chat, [i for i in items if (i.days_left or 0) >= -STALE_DAYS], wait)
                for hid, chat, wait in _homes(session, expiry_alert)
                for items in [get_expiring(session, hid, GetExpiringArgs(days=EXPIRY_DAYS))]
            ]
            return [
                (chat, msg.format_expiring(items, EXPIRY_DAYS), wait)
                for chat, items, wait in found
                if items
            ]

    for chat, text, wait in await asyncio.to_thread(texts):
        await _deliver(context, wait, partial(_send, context, chat, text))


async def low_stock_alert(context: Context) -> None:
    deps = _deps(context)

    def texts() -> list[tuple[int, str, datetime | None]]:
        with deps.sessions() as session:
            return [
                (chat, msg.format_low_stock(items), wait)
                for hid, chat, wait in _homes(session, low_stock_alert)
                for items in [low_stock(session, hid)]
                if items
            ]

    for chat, text, wait in await asyncio.to_thread(texts):
        await _deliver(context, wait, partial(_send, context, chat, text))


async def budget_digest(context: Context) -> None:
    deps = _deps(context)

    def texts() -> list[tuple[int, str, datetime | None]]:
        out = []
        with deps.sessions() as session:
            for hid, chat, wait in _homes(session, budget_digest):
                status = budget_status(session, hid)
                if status.budget is not None or status.spent:  # nothing to tell otherwise
                    out.append((chat, f"{msg.WEEKLY_DIGEST}\n{format_status(status)}", wait))
        return out

    for chat, text, wait in await asyncio.to_thread(texts):
        await _deliver(context, wait, partial(_send, context, chat, text))


async def sunday_plan(context: Context) -> None:
    deps = _deps(context)

    def homes() -> list[tuple[int, int, datetime | None]]:
        with deps.sessions() as session:
            return _homes(session, sunday_plan)

    for hid, chat, wait in await asyncio.to_thread(homes):
        await _deliver(context, wait, partial(_plan_for, context, deps, hid, chat))


async def _plan_for(context: Context, deps: Deps, hid: int, chat: int) -> None:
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


async def price_sync(context: Context) -> None:
    """Fresh prices before the day's carts; ~3 min, in a thread so the bot keeps answering.
    A failure (no network) raises, so it is not recorded and the next start catches it up."""
    if get_settings().price_provider == "mock":
        return  # the demo's prices are fixed; nothing to fetch
    count, embedded = await asyncio.to_thread(mercadona.sync)
    logger.info("price sync: %d products, %d new names embedded", count, embedded)


# (job, time of day, days it runs) for every scheduled job
JOBS: list[tuple[Job, time, tuple[int, ...]]] = [
    (expiry_alert, time(9, 0, tzinfo=TZ), tuple(range(7))),
    (sunday_plan, time(10, 0, tzinfo=TZ), (SUNDAY,)),
    (budget_digest, time(20, 0, tzinfo=TZ), (SUNDAY,)),
    (price_sync, time(8, 0, tzinfo=TZ), tuple(range(7))),
    (low_stock_alert, time(18, 0, tzinfo=TZ), tuple(range(7))),
]


def _recorded(job: Job) -> Job:
    """`job`, then note in `job_runs` that it ran (so a restart won't send it again)."""

    async def run(context: Context) -> None:
        await job(context)
        deps = _deps(context)

        def mark() -> None:
            with deps.sessions() as session:
                session.merge(JobRun(name=job.__name__, ran_at=datetime.now(TZ)))

        await asyncio.to_thread(mark)

    run.__name__ = job.__name__
    return run


def last_due(at: time, days: tuple[int, ...], now: datetime) -> datetime:
    """The latest time at or before `now` when a job at `at` on `days` was due."""
    today = now.astimezone(TZ).date()
    for back in range(8):
        day: date = today - timedelta(days=back)
        due = datetime.combine(day, at)
        if (day.weekday() + 1) % 7 in days and due <= now:  # PTB counts days from Sunday
            return due
    raise ValueError(f"no day in {days}")


async def catch_up(context: Context, now: datetime | None = None) -> None:
    """At start: run once each job missed in the last 3 h that has not run since."""
    now = now or datetime.now(TZ)
    deps = _deps(context)

    def last_runs() -> dict[str, datetime]:
        with deps.sessions() as session:
            return {r.name: r.ran_at for r in session.scalars(select(JobRun))}

    ran = await asyncio.to_thread(last_runs)
    for job, at, days in JOBS:
        due = last_due(at, days, now)
        last = ran.get(job.__name__)
        if now - due <= LATE and (last is None or last < due):
            logger.info("catching up %s, due %s", job.__name__, due)
            await _recorded(job)(context)


def schedule(app: Any) -> None:
    jobs = app.job_queue
    assert jobs is not None, "install python-telegram-bot[job-queue]"
    for job, at, days in JOBS:
        jobs.run_daily(_recorded(job), at, days=days, name=job.__name__, job_kwargs=LATE_OK)
        if get_settings().homeops_jobs_now:  # try them out: all of them 10 s after start
            jobs.run_once(_recorded(job), 10, name=f"{job.__name__}_now")
    if not get_settings().homeops_jobs_now:  # those already ran everything
        # "now" is the start time: a job falling due in the next 10 s runs on its own
        jobs.run_once(partial(catch_up, now=datetime.now(TZ)), 10, name="catch_up")
