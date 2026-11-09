"""The bot's cart buttons and «sí» / «no», with an in-memory cart store and real Postgres."""

import asyncio
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.agents.inventory import PendingReceipt
from homeops.bot import app, messages
from homeops.db import Budget, Cart, Expense, Household, Unit
from homeops.tools.finance import MONTHS
from homeops.tools.pantry import household_today
from homeops.tools.shopping import CartLine, PendingCart, format_cart
from tests.bot.test_handlers import CHAT, Harness

pytestmark = pytest.mark.db


class Carts:
    """Stands in for HomeOps: holds the pending cart and the notes the bot leaves."""

    def __init__(self, cart: PendingCart | None) -> None:
        self.cart = cart
        self.notes: list[str] = []

    def pending_cart(self, thread: str) -> PendingCart | None:
        return self.cart

    def set_cart(self, thread: str, cart: PendingCart | None, *, note: str | None = None) -> None:
        self.cart = cart
        if note:
            self.notes.append(note)


def _bot(session: Session) -> tuple[Harness, Carts]:
    bot = Harness(session)  # its model has no replies: nothing here may ask it
    line = CartLine(
        item="leche",
        store="mercadona",
        external_id="10381",
        name="Leche entera Hacendado",
        price=Decimal("0.96"),
        unit_size=Decimal(1000),
        unit=Unit.ML,
    )
    shown = bot.chat.add("🛒 …")
    carts = Carts(PendingCart(key="k1", lines=[line], message_id=shown.message_id))
    bot.context.bot_data["deps"].carts = carts
    return bot, carts


def _saved(session: Session) -> list[Cart]:
    return list(session.scalars(select(Cart)))


def test_approve_button_saves_once_and_updates_the_message(session: Session) -> None:
    bot, carts = _bot(session)

    bot.send(app.cart_button, button="cart_ok", key="k1")
    again = bot.send(app.cart_button, button="cart_ok", key="k1")

    [saved] = _saved(session)
    assert saved.total == Decimal("0.96") and saved.lines[0]["external_id"] == "10381"
    assert carts.cart is None and len(carts.notes) == 1
    assert carts.notes[0].startswith("✅ Compra aprobada: 0,96 €.")  # the agent hears it too
    assert (bot.chat.sent[1].text or "").endswith(carts.notes[0])  # the cart message says so
    assert bot.chat.sent[1].reply_markup is None  # no buttons left to tap
    assert again is not None and again.answers == [messages.CART_NOT_PENDING]


def test_bare_yes_or_no_answers_the_cart_without_the_model(session: Session) -> None:
    bot, carts = _bot(session)
    bot.send(app.text_reply, text="¡Sí!")
    assert len(_saved(session)) == 1 and carts.cart is None

    bot, carts = _bot(session)
    bot.send(app.text_reply, text="no")
    assert len(_saved(session)) == 1  # still only the first one
    assert carts.cart is None and "cancelada" in carts.notes[0]


def test_a_button_from_an_older_cart_does_nothing(session: Session) -> None:
    bot, carts = _bot(session)

    query = bot.send(app.cart_button, button="cart_ok", key="old")

    assert query is not None and query.answers == [messages.CART_NOT_PENDING]
    assert _saved(session) == [] and carts.cart is not None


def test_the_summary_is_what_the_buttons_approve() -> None:
    cart = PendingCart(key="k", lines=[])
    assert "No queda nada en la compra." in format_cart(cart)


def test_approving_an_over_budget_cart_says_so(session: Session) -> None:
    household = Household(name="Casa", telegram_chat_id=CHAT)
    session.add(household)
    session.flush()
    month = household_today(session, household.id).replace(day=1)
    session.add(Budget(household_id=household.id, month=month, amount=Decimal("0.50")))
    bot, carts = _bot(session)

    bot.send(app.cart_button, button="cart_ok", key="k1")

    assert len(_saved(session)) == 1  # approved anyway: the family decides
    assert "(0,46 € de más)." in carts.notes[0]  # 0,96 € against 0,50 €
    assert (bot.chat.sent[1].text or "").endswith(carts.notes[0])


def test_the_cheaper_button_approves_without_the_suggested_lines(session: Session) -> None:
    bot, carts = _bot(session)
    assert carts.cart is not None
    extra = carts.cart.lines[0].model_copy(update={"name": "Salmón", "price": Decimal("9.00")})
    carts.cart.lines.append(extra)
    carts.cart.drop = [2]
    rows = app._cart_buttons(carts.cart).inline_keyboard
    assert rows[-1][0].callback_data == "cart_cheap:k1"

    bot.send(app.cart_button, button="cart_cheap", key="k1")

    [saved] = _saved(session)
    assert saved.total == Decimal("0.96") and [line["name"] for line in saved.lines] == [
        "Leche entera Hacendado"
    ]


def test_a_failed_cheaper_save_retries_the_cheaper_cart(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, carts = _bot(session)
    assert carts.cart is not None
    extra = carts.cart.lines[0].model_copy(update={"name": "Salmón", "price": Decimal("9.00")})
    carts.cart.lines.append(extra)
    carts.cart.drop = [2]

    def broken(*_: object) -> str:
        raise RuntimeError("database down")

    monkeypatch.setattr(app, "approve_cart", broken)
    bot.send(app.cart_button, button="cart_cheap", key="k1")

    assert carts.cart is not None and carts.cart.drop == []  # pending again, for the retry
    # What the user chose, not the salmon they dropped
    assert [line.name for line in carts.cart.lines] == ["Leche entera Hacendado"]
    assert "Salmón" not in (bot.chat.sent[1].text or "")
    [buttons] = bot.chat.sent[1].reply_markup.inline_keyboard  # only ✅ / ❌
    assert [b.callback_data for b in buttons] == ["cart_ok:k1", "cart_no:k1"]


def test_the_report_command_sends_text_then_a_chart(session: Session) -> None:
    household = Household(name="Casa", telegram_chat_id=CHAT)
    session.add(household)
    session.flush()
    today = household_today(session, household.id)
    spent = Expense(household_id=household.id, amount=Decimal(12), spent_on=today)
    spent.by_category = {"Bebidas": "12.00"}
    session.add(spent)
    session.flush()
    bot, _ = _bot(session)

    bot.send(app.report, args=[MONTHS[today.month - 1]])

    *_, text, chart = bot.chat.sent.values()
    assert (text.text or "").startswith("📊 Informe de ")
    assert chart.photo and chart.photo[0].startswith(b"\x89PNG")


class Threads:
    """Pending receipt and cart per thread, like HomeOps' checkpointer."""

    def __init__(self) -> None:
        self.receipts: dict[str, PendingReceipt | None] = {}
        self.carts: dict[str, PendingCart | None] = {}

    def pending(self, thread: str) -> PendingReceipt | None:
        return self.receipts.get(thread)

    def set_pending(
        self, thread: str, pending: PendingReceipt | None, *, note: str | None = None
    ) -> None:
        self.receipts[thread] = pending

    def pending_cart(self, thread: str) -> PendingCart | None:
        return self.carts.get(thread)

    def set_cart(self, thread: str, cart: PendingCart | None, *, note: str | None = None) -> None:
        self.carts[thread] = cart


def test_a_cart_waiting_in_a_group_follows_it_to_the_supergroup(session: Session) -> None:
    bot, carts = _bot(session)
    threads = Threads()
    threads.carts[app.thread_for(-100)] = carts.cart
    deps = bot.context.bot_data["deps"]
    deps.agent = deps.carts = threads
    message = SimpleNamespace(chat_id=-100, migrate_to_chat_id=-1001)
    moved: Any = app.chat_moved  # takes the fakes in place of Telegram's objects

    asyncio.run(moved(SimpleNamespace(effective_message=message), bot.context))

    assert threads.pending_cart(app.thread_for(-1001)) == carts.cart
    assert threads.pending(app.thread_for(-1001)) is None  # no receipt was waiting
