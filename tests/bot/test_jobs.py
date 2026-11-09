"""The bot's proactive jobs: fake Telegram and agent, real Postgres."""

import asyncio
from datetime import datetime, time, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.orm import Session

from homeops.agents.inventory import PendingReceipt, Turn
from homeops.bot import app, jobs, messages
from homeops.db import Expense, Household, JobRun, PantryItem, Purchase, Unit
from homeops.providers import mercadona
from homeops.tools.pantry import household_today
from homeops.tools.shopping import CartLine, PendingCart
from tests.agents.test_inventory_agent import _receipt, reuse
from tests.bot.test_cart_handlers import Carts
from tests.bot.test_handlers import CHAT, Bot, Chat

pytestmark = pytest.mark.db

CART = PendingCart(
    key="k1",
    lines=[
        CartLine(
            item="leche",
            store="mercadona",
            external_id="10381",
            name="Leche entera Hacendado",
            price=Decimal("0.96"),
            unit_size=Decimal(1000),
            unit=Unit.ML,
        )
    ],
)


class Agent:
    """Stands in for HomeOps: answers the plan, then makes the cart (into `carts`)."""

    def __init__(self, carts: Carts, receipt: PendingReceipt | None = None) -> None:
        self.carts, self.receipt = carts, receipt
        self.asked: list[str] = []

    def pending(self, thread: str) -> PendingReceipt | None:
        return self.receipt

    def chat(self, thread: str, household_id: int, text: str) -> Turn:
        self.asked.append(text)
        if text == jobs.CART_ASK:
            self.carts.cart = CART
            return Turn("🛒 La compra: 0,96 €", None, None, cart_before=None, cart_after=CART)
        return Turn("Lunes: lentejas…", None, None)


def _run(session: Session, job: Any, agent: Agent | None = None) -> Chat:
    chat = Chat()
    carts = agent.carts if agent else None
    deps = app.Deps(frozenset(), lambda b: None, reuse(session), agent, carts=carts)  # type: ignore[arg-type, return-value]
    asyncio.run(job(SimpleNamespace(bot_data={"deps": deps}, bot=Bot(chat))))
    return chat


# A Wednesday at noon: outside the default quiet hours (22:00 to 08:00)
NOON = datetime(2026, 11, 4, 12, 0, tzinfo=jobs.TZ)


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "_now", lambda: NOON)


@pytest.fixture(autouse=True)
def syncs(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Never call Mercadona from the tests: catch_up at 09:30 would run the 08:00 sync."""
    calls: list[int] = []

    def fake() -> tuple[int, int]:
        calls.append(1)
        return 0, 0

    monkeypatch.setattr(mercadona, "sync", fake)
    return calls


@pytest.fixture
def hid(session: Session) -> int:
    home = Household(name="Casa", telegram_chat_id=CHAT)
    session.add(home)
    session.flush()
    return home.id


def test_expiry_alert_only_when_something_expires(session: Session, hid: int) -> None:
    assert _run(session, jobs.expiry_alert).texts() == []

    today = household_today(session, hid)
    for name, days in [("Yogur", 1), ("Arroz", 90), ("Leche", -1), ("Queso olvidado", -10)]:
        session.add(
            PantryItem(
                household_id=hid,
                name=name,
                quantity=Decimal(1),
                unit=Unit.UNIT,
                expires_at=today + timedelta(days=days),
            )
        )
    session.flush()

    [text] = _run(session, jobs.expiry_alert).texts()
    assert "Yogur" in text and "Leche" in text  # just expired still worth saying
    assert "Arroz" not in text and "Queso" not in text  # long gone: not every morning


def test_budget_digest_skipped_until_there_is_something_to_say(session: Session, hid: int) -> None:
    assert _run(session, jobs.budget_digest).texts() == []

    session.add(
        Expense(household_id=hid, amount=Decimal(12), spent_on=household_today(session, hid))
    )
    session.flush()

    [text] = _run(session, jobs.budget_digest).texts()
    assert text.startswith(messages.WEEKLY_DIGEST) and "12,00 €" in text


def test_sunday_plan_sends_plan_then_cart_with_buttons(session: Session, hid: int) -> None:
    agent = Agent(Carts(None))
    chat = _run(session, jobs.sunday_plan, agent)

    assert agent.asked == [jobs.PLAN_ASK, jobs.CART_ASK]
    plan, cart = chat.sent.values()
    assert plan.text is not None and plan.text.startswith(messages.SUNDAY_PLAN)
    assert cart.reply_markup is not None  # ✅ / ❌ answered by app.cart_button
    assert agent.carts.cart is not None and agent.carts.cart.message_id == cart.message_id


def test_sunday_plan_leaves_a_pending_receipt_or_cart_alone(session: Session, hid: int) -> None:
    waiting = _receipt()
    for agent in [Agent(Carts(None), receipt=waiting), Agent(Carts(CART))]:
        assert _run(session, jobs.sunday_plan, agent).texts() == []
        assert agent.asked == []


def _expiring_yogurt(session: Session, hid: int) -> None:
    today = household_today(session, hid)
    session.add(
        PantryItem(
            household_id=hid,
            name="Yogur",
            quantity=Decimal(1),
            unit=Unit.UNIT,
            expires_at=today + timedelta(days=1),
        )
    )
    session.flush()


def _catch_up_at(now: datetime) -> Any:
    async def job(context: Any) -> None:
        await jobs.catch_up(context, now=now)

    return job


# A Wednesday: only the daily 09:00 expiry alert can be due
WEDNESDAY_0930 = datetime(2026, 11, 4, 9, 30, tzinfo=jobs.TZ)


def test_catch_up_sends_a_missed_alert_once(session: Session, hid: int) -> None:
    _expiring_yogurt(session, hid)

    [text] = _run(session, _catch_up_at(WEDNESDAY_0930)).texts()
    assert "Yogur" in text
    assert session.get(JobRun, "expiry_alert") is not None
    # started again: it already went out after 09:00
    assert _run(session, _catch_up_at(WEDNESDAY_0930 + timedelta(minutes=5))).texts() == []


def test_catch_up_skips_runs_too_old_or_already_done(session: Session, hid: int) -> None:
    _expiring_yogurt(session, hid)
    assert _run(session, _catch_up_at(WEDNESDAY_0930 + timedelta(hours=3))).texts() == []

    session.add(JobRun(name="expiry_alert", ran_at=WEDNESDAY_0930 - timedelta(minutes=29)))
    session.flush()
    assert _run(session, _catch_up_at(WEDNESDAY_0930)).texts() == []


@pytest.mark.parametrize(
    ("now", "at", "days", "due"),
    [
        # Sunday 10:00, seen from Sunday 11:00 and from Monday 09:00
        (datetime(2026, 11, 8, 11), time(10), (jobs.SUNDAY,), datetime(2026, 11, 8, 10)),
        (datetime(2026, 11, 9, 9), time(10), (jobs.SUNDAY,), datetime(2026, 11, 8, 10)),
        # every day 09:00, seen from 08:00: yesterday's
        (datetime(2026, 11, 4, 8), time(9), tuple(range(7)), datetime(2026, 11, 3, 9)),
    ],
)
def test_last_due(now: datetime, at: time, days: tuple[int, ...], due: datetime) -> None:
    tz = jobs.TZ
    got = jobs.last_due(at.replace(tzinfo=tz), days, now.replace(tzinfo=tz))
    assert got == due.replace(tzinfo=tz)


def test_price_sync_runs_daily_and_sends_nothing(session: Session, syncs: list[int]) -> None:
    assert (jobs.price_sync, time(8, 0, tzinfo=jobs.TZ), tuple(range(7))) in jobs.JOBS

    assert _run(session, jobs.price_sync).texts() == []
    assert syncs == [1]


def test_a_message_the_family_turned_off_is_not_sent(session: Session, hid: int) -> None:
    _expiring_yogurt(session, hid)
    session.get_one(Household, hid).muted = ["expiry_alert"]
    session.flush()

    assert _run(session, jobs.expiry_alert).texts() == []


class Queue:
    """Stands in for the JobQueue: keeps what was put off and when for."""

    def __init__(self) -> None:
        self.held: list[tuple[Any, datetime]] = []
        self.kwargs: dict[str, Any] = {}

    def run_once(self, callback: Any, when: datetime, job_kwargs: dict[str, Any]) -> None:
        self.held.append((callback, when))
        self.kwargs = job_kwargs


def test_quiet_hours_hold_a_message_until_they_end(
    session: Session, hid: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    _expiring_yogurt(session, hid)
    monkeypatch.setattr(jobs, "_now", lambda: NOON.replace(hour=23, minute=30))
    chat, queue = Chat(), Queue()
    deps = app.Deps(frozenset(), lambda b: None, reuse(session), None)  # type: ignore[arg-type, return-value]
    context = SimpleNamespace(bot_data={"deps": deps}, bot=Bot(chat), job_queue=queue)

    asyncio.run(jobs.expiry_alert(context))  # type: ignore[arg-type]

    assert chat.texts() == []
    [(held, when)] = queue.held
    assert when == datetime(2026, 11, 5, 8, 0, tzinfo=jobs.TZ)
    assert queue.kwargs == jobs.LATE_OK  # still sent if the laptop wakes after 08:00
    asyncio.run(held(context))
    assert "Yogur" in chat.texts()[0]


@pytest.mark.parametrize(
    ("hour", "start", "end", "until"),
    [
        (23, 22, 8, datetime(2026, 11, 5, 8)),  # before midnight: tomorrow 08:00
        (3, 22, 8, datetime(2026, 11, 4, 8)),  # after midnight: today 08:00
        (12, 22, 8, None),
        (14, 13, 16, datetime(2026, 11, 4, 16)),  # a window within the day
        (8, 22, 8, None),  # the end hour itself is not quiet
        (23, 0, 0, None),  # /silencio no
    ],
)
def test_quiet_end(hour: int, start: int, end: int, until: datetime | None) -> None:
    now = datetime(2026, 11, 4, hour, 30, tzinfo=jobs.TZ)
    expected = until.replace(tzinfo=jobs.TZ) if until else None
    assert jobs.quiet_end(now, start, end) == expected


def test_low_stock_alert_names_a_staple_that_ran_out(session: Session, hid: int) -> None:
    today = household_today(session, hid)
    for weeks in (3, 2, 1):  # milk every Monday-ish, last one a week ago, none left
        session.add(
            Purchase(
                household_id=hid,
                name="Leche entera",
                quantity=Decimal(2),
                unit=Unit.L,
                bought_on=today - timedelta(weeks=weeks),
            )
        )
    session.flush()

    [text] = _run(session, jobs.low_stock_alert).texts()
    assert text == f"{messages.LOW_STOCK}\n• Leche entera (lo compráis cada ~7 días; no queda)"
