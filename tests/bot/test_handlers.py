"""The bot's handlers with fake Telegram objects, a fake vision model and real Postgres."""

import asyncio
from collections.abc import Coroutine
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.bot import app, messages
from homeops.db import Location, PantryItem, Unit
from homeops.vision.receipt import ParsedReceipt, ReceiptLine, ReceiptParse

pytestmark = pytest.mark.db

ME, STRANGER, CHAT = 111, 999, 111


# ------------------------------------------------------------- fake Telegram


@dataclass
class Chat:
    """Every message the bot sent or edited, by id."""

    sent: dict[int, "Message"] = field(default_factory=dict)

    def last(self) -> "Message":
        return self.sent[max(self.sent)]


@dataclass
class Message:
    chat: Chat
    text: str | None = None
    photo: tuple[Any, ...] = ()
    document: Any = None
    reply_markup: Any = None
    message_id: int = 0
    chat_id: int = CHAT

    async def reply_text(self, text: str, reply_markup: Any = None) -> "Message":
        reply = Message(
            self.chat, text, reply_markup=reply_markup, message_id=len(self.chat.sent) + 1
        )
        self.chat.sent[reply.message_id] = reply
        return reply

    async def edit_text(self, text: str, reply_markup: Any = None) -> None:
        self.text, self.reply_markup = text, reply_markup


@dataclass
class Bot:
    chat: Chat

    async def edit_message_text(
        self, text: str, chat_id: int, message_id: int, reply_markup: Any = None
    ) -> None:
        await self.chat.sent[message_id].edit_text(text, reply_markup)


@dataclass
class Query:
    data: str
    answers: list[str | None] = field(default_factory=list)

    async def answer(self, text: str | None = None) -> None:
        self.answers.append(text)


class Photo:
    async def get_file(self) -> Any:
        async def download_as_bytearray() -> bytearray:
            return bytearray(b"jpeg bytes")

        return SimpleNamespace(download_as_bytearray=download_as_bytearray)


# ------------------------------------------------------------------ harness


def _receipt(image: bytes) -> ReceiptParse:
    assert image == b"jpeg bytes"
    lines = [
        ReceiptLine(
            text="2 LECHE ENT. 1L",
            name="Leche entera",
            count=2,
            unit_price=0.89,
            line_total=1.78,
            is_food=True,
        ),
        ReceiptLine(text="BOLSA PLASTICO", name="Bolsa", line_total=0.15, is_food=False),
    ]
    receipt = ParsedReceipt(store="Mercadona", date_text="27/10/2026", lines=lines, total=1.93)
    return ReceiptParse(
        receipt=receipt, source="vision", lines_sum=1.93, totals_match=True, seconds=1
    )


class Harness:
    def __init__(self, session: Session, read_receipt: Any = _receipt) -> None:
        self.session = session
        self.chat = Chat()
        self.reads = 0

        def read(image: bytes) -> ReceiptParse:
            self.reads += 1
            result: ReceiptParse = read_receipt(image)
            return result

        deps = app.Deps(
            allowed_users=frozenset({ME}),
            read_receipt=read,
            sessions=lambda: nullcontext(session),
        )
        self.context = SimpleNamespace(
            bot_data={"deps": deps}, chat_data={}, args=[], bot=Bot(self.chat)
        )

    def send(
        self,
        handler: Any,
        *,
        user: int = ME,
        text: str | None = None,
        photo: bool = False,
        button: str | None = None,
        args: list[str] | None = None,
    ) -> Query | None:
        message = Message(self.chat, text, photo=(Photo(),) if photo else ())
        query = None
        if button is not None:
            action = button
            key = next(reversed(self.context.chat_data["drafts"]), "gone")
            query = Query(f"{action}:{key}")
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=user, full_name="Ana"),
            effective_chat=SimpleNamespace(id=CHAT),
            effective_message=message,
            callback_query=query,
        )
        self.context.args = args or []
        coro: Coroutine[Any, Any, None] = handler(update, self.context)
        asyncio.run(coro)
        return query

    def stock(self) -> list[tuple[str, float, Unit, Location]]:
        rows = self.session.scalars(select(PantryItem).order_by(PantryItem.name))
        return [(r.name, float(r.quantity), r.unit, r.location) for r in rows]


@pytest.fixture
def bot(session: Session) -> Harness:
    return Harness(session)


# -------------------------------------------------------------------- tests


def test_strangers_are_told_their_id_and_nothing_else(bot: Harness) -> None:
    bot.send(app.receipt_photo, user=STRANGER, photo=True)

    assert bot.chat.last().text == messages.DENIED.format(user_id=STRANGER)
    assert bot.reads == 0


def test_receipt_photo_shows_draft_with_buttons_then_saves_on_add(bot: Harness) -> None:
    bot.send(app.receipt_photo, photo=True)

    draft_message = bot.chat.last()
    assert draft_message.text is not None
    assert "1. Leche entera — 2 l" in draft_message.text
    assert "No van a la despensa: Bolsa." in draft_message.text
    assert draft_message.text.endswith(messages.ASK)
    [[add, cancel]] = draft_message.reply_markup.inline_keyboard
    assert (add.text, cancel.text) == ("✅ Añadir", "❌ Cancelar")
    assert bot.stock() == []  # nothing saved before the user confirms

    query = bot.send(app.receipt_button, button="add")

    assert query is not None and query.answers == [None]
    assert bot.stock() == [("Leche entera", 2.0, Unit.L, Location.PANTRY)]  # UHT brick
    assert draft_message.text.startswith("🧾 Mercadona · 27/10/2026 · 1,93 €\n\n✅ Añadido:")
    assert draft_message.reply_markup is None  # buttons gone


def test_second_tap_does_not_save_twice(bot: Harness) -> None:
    bot.send(app.receipt_photo, photo=True)
    key = next(iter(bot.context.chat_data["drafts"]))
    bot.send(app.receipt_button, button="add")

    late = Query(f"add:{key}")
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=ME, full_name="Ana"),
        effective_chat=SimpleNamespace(id=CHAT),
        effective_message=None,
        callback_query=late,
    )
    asyncio.run(app.receipt_button(update, bot.context))  # type: ignore[arg-type]

    assert late.answers == [messages.NOT_PENDING]
    assert len(bot.stock()) == 1


def test_cancel_keeps_the_list_and_saves_nothing(bot: Harness) -> None:
    bot.send(app.receipt_photo, photo=True)
    bot.send(app.receipt_button, button="cancel")

    assert bot.chat.last().text is not None
    assert bot.chat.last().text.endswith(messages.CANCELLED)  # type: ignore[union-attr]
    assert bot.stock() == []


@pytest.mark.parametrize(("answer", "saved"), [("¡Sí!", True), ("vale", True), ("No", False)])
def test_text_answers_the_latest_receipt(bot: Harness, answer: str, saved: bool) -> None:
    bot.send(app.receipt_photo, photo=True)
    bot.send(app.text_reply, text=answer)

    assert bool(bot.stock()) is saved
    assert bot.context.chat_data["drafts"] == {}


def test_text_without_pending_receipt_or_unknown_text(bot: Harness) -> None:
    bot.send(app.text_reply, text="sí")
    assert bot.chat.last().text == messages.NOTHING_PENDING

    bot.send(app.text_reply, text="¿qué hay para cenar?")
    assert bot.chat.last().text == messages.NOT_UNDERSTOOD


def test_unreadable_photo_says_so(session: Session) -> None:
    def broken(image: bytes) -> ReceiptParse:
        raise RuntimeError("model down")

    bot = Harness(session, read_receipt=broken)
    bot.send(app.receipt_photo, photo=True)

    assert bot.chat.last().text == messages.UNREADABLE
    assert bot.context.chat_data.get("drafts", {}) == {}


def test_pantry_and_expiring_commands(bot: Harness) -> None:
    bot.send(app.pantry)
    assert "vacía" in (bot.chat.last().text or "")

    bot.send(app.receipt_photo, photo=True)
    bot.send(app.receipt_button, button="add")

    bot.send(app.pantry)
    assert (bot.chat.last().text or "").startswith("🥫 Despensa\n• Leche entera — 2 l")
    bot.send(app.expiring, args=["100"])
    assert (bot.chat.last().text or "").startswith("⏰ Caduca en los próximos 100 días:")
