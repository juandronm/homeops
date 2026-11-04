"""The bot's proactive jobs: fake Telegram and agent, real Postgres."""

import asyncio
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.orm import Session

from homeops.agents.inventory import PendingReceipt, Turn
from homeops.bot import app, jobs, messages
from homeops.db import Expense, Household, PantryItem, Unit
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
