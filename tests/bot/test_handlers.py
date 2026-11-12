"""The bot's handlers: fake Telegram objects, fake vision, scripted agent model, real Postgres."""

import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.agents.inventory import InventoryAgent, PendingReceipt
from homeops.bot import app, messages
from homeops.db import Household, Location, PantryItem, Unit
from homeops.vision.receipt import ParsedReceipt, ReceiptLine, ReceiptParse
from tests.agents.test_inventory_agent import reuse
from tests.fake_llm import ScriptedModel, call, tools

pytestmark = pytest.mark.db

ME, STRANGER, CHAT = 111, 999, 111
THREAD = f"telegram:{CHAT}"


# ------------------------------------------------------------- fake Telegram


@dataclass
class Chat:
    """Every message the bot sent or edited, by id."""

    sent: dict[int, "Message"] = field(default_factory=dict)

    def add(self, text: str, reply_markup: Any = None) -> "Message":
        message = Message(self, text, reply_markup=reply_markup, message_id=len(self.sent) + 1)
        self.sent[message.message_id] = message
        return message

    def last(self) -> "Message":
        return self.sent[max(self.sent)]

    def texts(self) -> list[str]:
        return [m.text or "" for m in self.sent.values()]


@dataclass
class Message:
    chat: Chat
    text: str | None = None
    photo: tuple[Any, ...] = ()
    document: Any = None
    reply_markup: Any = None
    message_id: int = 0
    chat_id: int = CHAT
    caption: str | None = None
    reply_to_message: Any = None

    async def reply_text(self, text: str, reply_markup: Any = None) -> "Message":
        return self.chat.add(text, reply_markup)

    async def reply_photo(self, photo: bytes) -> "Message":
        sent = self.chat.add("")
        sent.photo = (photo,)
        return sent

    async def edit_text(self, text: str, reply_markup: Any = None) -> None:
        self.text, self.reply_markup = text, reply_markup


@dataclass
class Bot:
    chat: Chat
    id: int = 42
    username: str = "HomeOpsBot"
    actions: list[str] = field(default_factory=list)

    async def edit_message_text(
        self, text: str, chat_id: int, message_id: int, reply_markup: Any = None
    ) -> None:
        await self.chat.sent[message_id].edit_text(text, reply_markup)

    async def send_message(self, chat_id: int, text: str, reply_markup: Any = None) -> Message:
        return self.chat.add(text, reply_markup)

    async def send_chat_action(self, chat_id: int, action: str) -> None:
        self.actions.append(action)


@dataclass
class Query:
    data: str
    answers: list[str | None] = field(default_factory=list)

    async def answer(self, text: str | None = None) -> None:
        self.answers.append(text)


class Photo:
    file_size: int | None = None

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
        ReceiptLine(text="PAN BARRA", name="Pan", line_total=0.65, is_food=True),
        ReceiptLine(text="BOLSA PLASTICO", name="Bolsa", line_total=0.15, is_food=False),
    ]
    receipt = ParsedReceipt(store="Mercadona", date_text="27/10/2026", lines=lines, total=2.58)
    return ReceiptParse(
        receipt=receipt, source="vision", lines_sum=2.58, totals_match=True, seconds=1
    )


class Harness:
    def __init__(self, session: Session, *replies: Any, read_receipt: Any = _receipt) -> None:
        self.session = session
        self.chat = Chat()
        self.reads = 0
        self.model = ScriptedModel.replying(*replies)
        self.agent = InventoryAgent(self.model, reuse(session), checkpointer=InMemorySaver())

        def read(image: bytes) -> ReceiptParse:
            self.reads += 1
            result: ReceiptParse = read_receipt(image)
            return result

        deps = app.Deps(
            allowed_users=frozenset({ME}),
            read_receipt=read,
            sessions=reuse(session),
            agent=self.agent,
        )
        self.context = SimpleNamespace(bot_data={"deps": deps}, args=[], bot=Bot(self.chat))

    def pending(self) -> PendingReceipt | None:
        return self.agent.pending(THREAD)

    def send(
        self,
        handler: Any,
        *,
        user: int = ME,
        text: str | None = None,
        photo: bool = False,
        button: str | None = None,
        key: str | None = None,
        args: list[str] | None = None,
        chat_type: str = "private",
        reply_to: Any = None,
    ) -> Query | None:
        message = Message(self.chat, text, photo=(Photo(),) if photo else ())
        message.reply_to_message = reply_to
        query = None
        if button is not None:
            pending = self.pending()
            query = Query(f"{button}:{key or (pending.key if pending else 'gone')}")
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=user, full_name="Ana", first_name="Ana"),
            effective_chat=SimpleNamespace(id=CHAT, type=chat_type),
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


# ---------------------------------------------------------------- receipts


def test_strangers_are_told_their_id_and_nothing_else(bot: Harness) -> None:
    bot.send(app.receipt_photo, user=STRANGER, photo=True)
    bot.send(app.text_reply, user=STRANGER, text="hola")

    assert bot.chat.texts() == [messages.DENIED.format(user_id=STRANGER)] * 2
    assert bot.reads == 0 and bot.model.seen == []


def test_receipt_photo_shows_draft_with_buttons_then_saves_on_add(bot: Harness) -> None:
    bot.send(app.receipt_photo, photo=True)

    draft_message = bot.chat.last()
    assert draft_message.text is not None
    assert "1. Leche entera — 2 l" in draft_message.text
    assert "No van a la despensa: Bolsa." in draft_message.text
    assert draft_message.text.endswith(messages.ASK)
    [[add, cancel]] = draft_message.reply_markup.inline_keyboard
    assert (add.text, cancel.text) == ("✅ Añadir", "❌ Cancelar")
    pending = bot.pending()  # kept in the agent's conversation, not in memory
    assert pending is not None and pending.message_id == draft_message.message_id
    assert bot.stock() == []  # nothing saved before the user confirms

    query = bot.send(app.receipt_button, button="add")

    assert query is not None and query.answers == [None]
    assert bot.stock() == [
        ("Leche entera", 2.0, Unit.L, Location.PANTRY),  # UHT brick
        ("Pan", 1.0, Unit.UNIT, Location.PANTRY),
    ]
    assert draft_message.text.startswith("🧾 Mercadona · 27/10/2026 · 2,58 €\n\n✅ Añadido:")
    assert draft_message.reply_markup is None  # buttons gone
    assert bot.pending() is None
    notes = [
        m.text for m in bot.agent.graph.get_state(bot.agent._config(THREAD)).values["messages"]
    ]
    assert notes[-1] == messages.SAVED_NOTE.format(count=2)  # the model knows it was saved


def test_old_buttons_and_double_taps_save_nothing_more(bot: Harness) -> None:
    bot.send(app.receipt_photo, photo=True)
    first = bot.pending()
    assert first is not None and first.message_id is not None
    bot.send(app.receipt_photo, photo=True)  # a second photo replaces the first

    assert (bot.chat.sent[first.message_id].text or "").endswith(messages.REPLACED)
    stale = bot.send(app.receipt_button, button="add", key=first.key)
    assert stale is not None and stale.answers == [messages.NOT_PENDING]
    assert bot.stock() == []

    bot.send(app.receipt_button, button="add")
    late = bot.send(app.receipt_button, button="add", key="whatever")
    assert late is not None and late.answers == [messages.NOT_PENDING]
    assert len(bot.stock()) == 2


def test_the_same_receipt_again_says_so_and_adds_nothing(bot: Harness) -> None:
    bot.send(app.receipt_photo, photo=True)
    bot.send(app.receipt_button, button="add")
    before = bot.stock()

    bot.send(app.receipt_photo, photo=True)  # resent photo
    bot.send(app.receipt_button, button="add")

    assert bot.stock() == before
    assert (bot.chat.last().text or "").endswith(messages.ALREADY_SAVED)
    notes = [
        m.text for m in bot.agent.graph.get_state(bot.agent._config(THREAD)).values["messages"]
    ]
    assert notes[-1] == messages.ALREADY_SAVED_NOTE


def test_cancel_keeps_the_list_and_saves_nothing(bot: Harness) -> None:
    bot.send(app.receipt_photo, photo=True)
    bot.send(app.receipt_button, button="cancel")

    assert (bot.chat.last().text or "").endswith(messages.CANCELLED)
    assert bot.stock() == [] and bot.pending() is None


@pytest.mark.parametrize(("answer", "saved"), [("¡Sí!", True), ("vale", True), ("No", False)])
def test_bare_yes_or_no_answers_the_receipt_without_the_model(
    bot: Harness, answer: str, saved: bool
) -> None:
    bot.send(app.receipt_photo, photo=True)
    bot.send(app.text_reply, text=answer)

    assert bool(bot.stock()) is saved
    assert bot.pending() is None
    assert bot.model.seen == []


def test_unreadable_photo_says_so(session: Session) -> None:
    def broken(image: bytes) -> ReceiptParse:
        raise RuntimeError("model down")

    bot = Harness(session, read_receipt=broken)
    bot.send(app.receipt_photo, photo=True)

    assert bot.chat.last().text == messages.UNREADABLE
    assert bot.pending() is None


# --------------------------------------------------------------- free text


def test_free_text_goes_to_the_agent(session: Session) -> None:
    bot = Harness(session, tools(call("list_pantry", name="huevos")), "No te quedan huevos.")

    bot.send(app.text_reply, text="¿tengo huevos?")

    assert bot.chat.last().text == "No te quedan huevos."
    assert bot.context.bot.actions == ["typing"]


TO_BOT = SimpleNamespace(from_user=SimpleNamespace(id=Bot.id))  # a reply to one of its messages


def test_start_in_a_group_says_the_reminders_come_there(bot: Harness) -> None:
    bot.send(app.start, chat_type="group")

    assert bot.chat.texts() == [messages.WELCOME_GROUP]


def test_strangers_in_a_group_get_no_reply(bot: Harness) -> None:
    bot.send(app.text_reply, user=STRANGER, text="@HomeOpsBot hola", chat_type="group")

    assert bot.chat.texts() == [] and bot.model.seen == []


def test_group_chatter_is_ignored(bot: Harness) -> None:
    bot.send(app.text_reply, text="sí, mañana voy yo", chat_type="group")
    bot.send(app.receipt_photo, photo=True, chat_type="group")  # a holiday photo

    assert bot.chat.texts() == [] and bot.model.seen == [] and bot.reads == 0


def test_a_mention_in_a_group_reaches_the_agent_without_the_mention(session: Session) -> None:
    bot = Harness(session, tools(call("list_pantry", name="huevos")), "No te quedan huevos.")

    bot.send(app.text_reply, text="@homeopsbot ¿tengo huevos?", chat_type="group")

    assert bot.chat.last().text == "No te quedan huevos."
    assert bot.model.seen[0][-1].text == "¿tengo huevos?"


def test_a_bare_mention_gets_the_help(bot: Harness) -> None:
    bot.send(app.text_reply, text="@HomeOpsBot", chat_type="group")

    assert bot.chat.texts() == [messages.HELP] and bot.model.seen == []


def test_in_a_group_the_receipt_says_who_saved_it(bot: Harness) -> None:
    bot.send(app.receipt_photo, photo=True, chat_type="group", reply_to=TO_BOT)
    bot.send(app.text_reply, text="sí", chat_type="group")  # not to the bot: nothing happens
    assert bot.pending() is not None

    bot.send(app.receipt_button, button="add", chat_type="group")

    assert bot.pending() is None
    assert (bot.chat.last().text or "").endswith("— Ana")


def test_agent_correction_reposts_the_receipt_with_fresh_buttons(session: Session) -> None:
    bot = Harness(session, tools(call("receipt_remove_line", number=2)), "Quitado el pan.")
    bot.send(app.receipt_photo, photo=True)
    old = bot.pending()
    assert old is not None and old.message_id is not None

    bot.send(app.text_reply, text="quita el pan")

    reply, new_draft = bot.chat.sent[max(bot.chat.sent) - 1], bot.chat.last()
    assert reply.text == "Quitado el pan."
    assert new_draft.text is not None and "Pan" not in new_draft.text.split("\n\n")[1]
    assert new_draft.reply_markup is not None
    assert bot.chat.sent[old.message_id].text.endswith(messages.UPDATED_BELOW)  # type: ignore[union-attr]
    assert bot.chat.sent[old.message_id].reply_markup is None
    now = bot.pending()
    assert now is not None and now.message_id == new_draft.message_id

    bot.send(app.receipt_button, button="add")  # the new buttons save the corrected list
    assert [name for name, *_ in bot.stock()] == ["Leche entera"]


def test_agent_failure_is_reported(session: Session) -> None:
    bot = Harness(session)  # no scripted replies: the model raises

    bot.send(app.text_reply, text="¿qué caduca?")

    assert bot.chat.last().text == messages.AGENT_FAILED


# ------------------------------------------------------------------ limits


def test_a_long_message_is_refused_before_the_model(session: Session) -> None:
    bot = Harness(session)  # no scripted replies: reaching the model would fail

    bot.send(app.text_reply, text="leche " * 200)

    assert bot.chat.last().text == messages.TOO_LONG.format(limit=app.MAX_TEXT)


def test_too_many_messages_get_one_warning_and_no_model(session: Session) -> None:
    bot = Harness(session, "Hola.", "Hola.")  # a reply with no tool call is asked again
    bot.context.bot_data["deps"].rate = app.RateLimit(limit=1)

    for _ in range(3):
        bot.send(app.text_reply, text="hola")

    assert bot.chat.texts() == ["Hola.", messages.TOO_FAST]


def test_an_image_over_the_download_limit_is_refused(
    bot: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Photo, "file_size", app.MAX_FILE_BYTES + 1)

    bot.send(app.receipt_photo, photo=True)

    assert bot.chat.texts() == [messages.TOO_BIG]
    assert bot.reads == 0


def test_an_unhandled_error_still_answers(bot: Harness) -> None:
    update = SimpleNamespace(effective_message=Message(bot.chat))

    asyncio.run(app._on_error(update, SimpleNamespace(error=RuntimeError("db down"))))  # type: ignore[arg-type]

    assert bot.chat.texts() == [messages.FAILED]


# ---------------------------------------------------------------- commands


def test_pantry_and_expiring_commands(bot: Harness) -> None:
    bot.send(app.pantry)
    assert "vacía" in (bot.chat.last().text or "")

    bot.send(app.receipt_photo, photo=True)
    bot.send(app.receipt_button, button="add")

    bot.send(app.pantry)
    assert (bot.chat.last().text or "").startswith("🥫 Despensa\n• Leche entera — 2 l")
    bot.send(app.expiring, args=["100"])
    assert (bot.chat.last().text or "").startswith("⏰ Caduca en los próximos 100 días:")


def _home(session: Session) -> Household:
    return session.scalars(select(Household)).one()


def test_avisos_lists_and_toggles_a_message(bot: Harness) -> None:
    bot.send(app.notices)
    assert "✅ Presupuesto" in bot.chat.last().text  # type: ignore[operator]

    bot.send(app.notices, args=["presupuesto"])
    assert "❌ Presupuesto" in bot.chat.last().text  # type: ignore[operator]
    assert _home(bot.session).muted == ["budget_digest"]

    bot.send(app.notices, args=["presupuesto"])
    assert _home(bot.session).muted == []


def test_silencio_sets_or_removes_the_quiet_hours(bot: Harness) -> None:
    bot.send(app.quiet_hours, args=["23", "7"])
    home = _home(bot.session)
    assert (home.quiet_from, home.quiet_until) == (23, 7)
    assert "23:00 a 07:00" in bot.chat.last().text  # type: ignore[operator]

    for bad in (["25", "7"], ["²", "7"]):  # "²" passes isdigit() but not int()
        bot.send(app.quiet_hours, args=bad)
        assert bot.chat.last().text == messages.QUIET_HOW
    assert (home.quiet_from, home.quiet_until) == (23, 7)

    bot.send(app.quiet_hours, args=["no"])
    assert (home.quiet_from, home.quiet_until) == (0, 0)
