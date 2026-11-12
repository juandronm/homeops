"""Telegram bot: receipt photos, free-text chat with HomeOps, commands.

Long polling, so it runs on this PC with no public URL or open port:

    uv run python -m homeops.bot

Handlers stay thin: the work is done by `parse_receipt`, HomeOps (supervisor
+ agents) and the pantry tools, all sync, so they run in a thread (`asyncio.to_thread`).
Each chat is one agent conversation, kept in Postgres by the LangGraph
checkpointer, so a receipt waiting for ✅ survives a restart.
"""

import asyncio
import logging
import re
import secrets
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Coroutine
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Protocol

from sqlalchemy.orm import Session
from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ChatType
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from homeops.agents.finance import FinanceAgent
from homeops.agents.inventory import PendingReceipt, Turn, save_receipt
from homeops.bot import messages as msg
from homeops.bot.households import household_for, move_chat
from homeops.db.models import Household
from homeops.tools.expiry import Classifier
from homeops.tools.finance import MONTHS
from homeops.tools.matching import contains
from homeops.tools.pantry import (
    AddItemsResult,
    GetExpiringArgs,
    ListPantryArgs,
    get_expiring,
    list_pantry,
)
from homeops.tools.report import format_report, monthly_report, report_chart
from homeops.tools.shopping import CANCELLED as CART_CANCELLED
from homeops.tools.shopping import PendingCart, approve_cart, format_cart
from homeops.vision.draft import ReceiptDraft
from homeops.vision.receipt import ReceiptParse

logger = logging.getLogger(__name__)

Context = ContextTypes.DEFAULT_TYPE
Handler = Callable[[Update, Context], Coroutine[Any, Any, None]]

# Answers to a pending receipt handled without the model (instant)
_YES = {"si", "vale", "ok", "okay", "dale", "anadelo", "guardalo", "perfecto", "yes"}
_NO = {"no", "cancela", "cancelar", "cancelalo", "olvidalo"}


# 12 messages of history must fit qwen3:8b's 8k-token context with the prompt and tools;
# past it Ollama silently drops the start of the prompt, where the instructions are
MAX_TEXT = 1000  # characters
MAX_FILE_BYTES = 20 * 1024 * 1024  # the most a bot may download from Telegram


@dataclass
class RateLimit:
    """At most `limit` model turns (messages, receipt photos) per person per `window` s.

    In-memory, per process: the bot is one process for one household.
    """

    limit: int = 10
    window: float = 60.0
    times: dict[int, deque[float]] = field(default_factory=dict)
    warned: set[int] = field(default_factory=set)

    def allow(self, user: int, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        times = self.times.setdefault(user, deque())
        while times and now - times[0] >= self.window:
            times.popleft()
        if len(times) >= self.limit:
            return False
        times.append(now)
        self.warned.discard(user)
        return True

    def warn(self, user: int) -> bool:
        """True only for the first refusal in a row, so a burst gets one warning, not one each."""
        first = user not in self.warned
        self.warned.add(user)
        return first


async def _refused(update: Update, context: Context) -> bool:
    """Over the rate limit: warn once and tell the handler to stop."""
    user = update.effective_user
    assert user is not None and update.effective_message is not None
    rate = _deps(context).rate
    if rate.allow(user.id):
        return False
    logger.warning("rate limit: user %s", user.id)
    if rate.warn(user.id):
        await update.effective_message.reply_text(msg.TOO_FAST)
    return True


class Assistant(Protocol):
    """What the bot needs from HomeOps (or, in tests, from the inventory agent alone)."""

    def pending(self, thread: str) -> PendingReceipt | None: ...

    def set_pending(
        self, thread: str, pending: PendingReceipt | None, *, note: str | None = None
    ) -> None: ...

    def chat(
        self, thread: str, household_id: int, text: str, speaker: str | None = None
    ) -> Turn: ...


class Carts(Protocol):
    """Where the pending shopping cart lives (HomeOps); the bot reads and clears it."""

    def pending_cart(self, thread: str) -> PendingCart | None: ...

    def set_cart(
        self, thread: str, cart: PendingCart | None, *, note: str | None = None
    ) -> None: ...


@dataclass
class Deps:
    """What the handlers need from the rest of HomeOps; tests pass fakes."""

    allowed_users: frozenset[int]
    read_receipt: Callable[[bytes], ReceiptParse]
    sessions: Callable[[], AbstractContextManager[Session]]
    agent: Assistant
    classify: Classifier | None = None
    carts: Carts | None = None  # None: no shopping carts (tests of the inventory agent alone)
    rate: RateLimit = field(default_factory=RateLimit)
    # One receipt at a time: two photos at once would fight over the GPU
    vision_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Handlers already run one at a time; this also keeps the scheduled jobs (bot/jobs.py)
    # out of the conversation while a handler uses it, and the reverse: two turns saved at
    # once would drop one (a cart proposed on Sunday lost to «me he comido 2 yogures»).
    # shortcut: one lock for every chat, fine for one household; one per thread for more.
    chat_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _deps(context: Context) -> Deps:
    deps: Deps = context.bot_data["deps"]
    return deps


def members_only(handler: Handler) -> Handler:
    """Answer only allowed users; tell anyone else their id so they can be added."""

    @wraps(handler)
    async def guarded(update: Update, context: Context) -> None:
        user = update.effective_user
        deps = _deps(context)
        if user is not None and user.id in deps.allowed_users:
            async with deps.chat_lock:
                await handler(update, context)
            return
        logger.warning("ignored update from user %s", user.id if user else None)
        if update.callback_query is not None:
            await update.callback_query.answer("🔒")
        # Not in a group: a relative left off the list would get it under every message
        elif update.effective_message is not None and user is not None and not _group(update):
            await update.effective_message.reply_text(msg.DENIED.format(user_id=user.id))

    return guarded


def _group(update: Update) -> bool:
    assert update.effective_chat is not None
    return update.effective_chat.type in (ChatType.GROUP, ChatType.SUPERGROUP)


async def _member(update: Update, context: Context, *, claim: bool = False) -> tuple[int, str]:
    """(household id, the sender's member name); a group chat becomes the household's chat.

    `claim`: /start in a group, which moves the reminders there from any other chat.
    """
    user, chat = update.effective_user, update.effective_chat
    assert user is not None and chat is not None
    sessions, group = _deps(context).sessions, _group(update)

    def link() -> tuple[int, str]:
        with sessions() as session:
            return household_for(
                session,
                user_id=user.id,
                chat_id=chat.id,
                name=user.full_name or str(user.id),
                group=group,
                claim=claim,
            )

    return await asyncio.to_thread(link)


async def _household(update: Update, context: Context) -> int:
    return (await _member(update, context))[0]


def _addressed(update: Update, context: Context) -> str | None:
    """The message's text, or None in a group when it is not said to the bot.

    In a group only an @mention or a reply to the bot counts, so family chatter
    («sí, mañana voy») never reaches the model or answers a pending cart.
    BotFather's privacy mode already filters this way; this also covers a bot made admin.
    """
    message = update.effective_message
    assert message is not None
    text = message.text or message.caption or ""
    if not _group(update):
        return text
    mention = f"@{context.bot.username}"
    if mention.lower() in text.lower():
        return re.sub(re.escape(mention), "", text, flags=re.IGNORECASE).strip()
    replied = message.reply_to_message
    sender = replied.from_user if replied is not None else None
    return text if sender is not None and sender.id == context.bot.id else None


def _by(update: Update) -> str:
    """In a group, who tapped ✅ / ❌ (or said «sí»), so the family knows."""
    user = update.effective_user
    return f"\n— {user.first_name}" if _group(update) and user is not None else ""


# ------------------------------------------------------------------ commands


@members_only
async def start(update: Update, context: Context) -> None:
    group = _group(update)
    await _member(update, context, claim=group)
    assert update.effective_message is not None
    await update.effective_message.reply_text(msg.WELCOME_GROUP if group else msg.WELCOME)


@members_only
async def help_command(update: Update, context: Context) -> None:
    assert update.effective_message is not None
    await update.effective_message.reply_text(msg.HELP)


@members_only
async def pantry(update: Update, context: Context) -> None:
    hid = await _household(update, context)
    sessions = _deps(context).sessions

    def read() -> str:
        with sessions() as session:
            return msg.format_pantry(list_pantry(session, hid, ListPantryArgs()))

    await _reply_long(update, await asyncio.to_thread(read))


@members_only
async def expiring(update: Update, context: Context) -> None:
    days = 7
    if context.args:
        with suppress(ValueError):
            days = max(0, min(int(context.args[0]), 365))
    hid = await _household(update, context)
    sessions = _deps(context).sessions

    def read() -> str:
        with sessions() as session:
            items = get_expiring(session, hid, GetExpiringArgs(days=days))
            return msg.format_expiring(items, days)

    await _reply_long(update, await asyncio.to_thread(read))


@members_only
async def report(update: Update, context: Context) -> None:
    """/informe [mes]: the month's spending as text, then as a chart. No model involved."""
    said = " ".join(context.args or [])
    month = next((n for n, name in enumerate(MONTHS, 1) if contains(said, name)), None)
    hid = await _household(update, context)
    sessions = _deps(context).sessions

    def read() -> tuple[str, bytes | None]:
        with sessions() as session:
            r = monthly_report(session, hid, month)
            return format_report(r), report_chart(r)

    text, chart = await asyncio.to_thread(read)
    assert update.effective_message is not None
    await update.effective_message.reply_text(text)
    if chart is not None:
        await update.effective_message.reply_photo(chart)


@members_only
async def notices(update: Update, context: Context) -> None:
    """/avisos: which proactive messages are on; /avisos presupuesto turns that one on or off."""
    said = " ".join(context.args or [])
    job = next((j for name, (j, _) in msg.NOTICES.items() if contains(said, name)), None)
    hid = await _household(update, context)
    sessions = _deps(context).sessions

    def run() -> str:
        with sessions() as session:
            home = session.get_one(Household, hid)
            if job is not None:
                home.muted = sorted(set(home.muted) ^ {job})
            return msg.format_notices(home.muted, home.quiet_from, home.quiet_until)

    await _reply_long(update, await asyncio.to_thread(run))


@members_only
async def quiet_hours(update: Update, context: Context) -> None:
    """/silencio 23 7: messages due 23:00 to 07:00 wait until 07:00; /silencio no: none."""
    args = [a.lower() for a in context.args or []]
    if args == ["no"]:
        hours = (0, 0)
    elif len(args) == 2 and all(a.isdecimal() and int(a) <= 23 for a in args):
        hours = (int(args[0]), int(args[1]))
    else:
        assert update.effective_message is not None
        await update.effective_message.reply_text(msg.QUIET_HOW)
        return
    hid = await _household(update, context)
    sessions = _deps(context).sessions

    def run() -> str:
        with sessions() as session:
            home = session.get_one(Household, hid)
            home.quiet_from, home.quiet_until = hours
            return msg.format_notices(home.muted, home.quiet_from, home.quiet_until)

    await _reply_long(update, await asyncio.to_thread(run))


async def _reply_long(update: Update, text: str) -> None:
    """A big pantry runs past Telegram's 4096-character limit: send it in pieces."""
    assert update.effective_message is not None
    for piece in msg.split_message(text):
        await update.effective_message.reply_text(piece)


# ------------------------------------------------------------------ receipts


def thread_for(chat_id: int) -> str:
    """One agent conversation per Telegram chat."""
    return f"telegram:{chat_id}"


def _thread(update: Update) -> str:
    assert update.effective_chat is not None
    return thread_for(update.effective_chat.id)


def _buttons(key: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("✅ Añadir", callback_data=f"add:{key}"),
                InlineKeyboardButton("❌ Cancelar", callback_data=f"cancel:{key}"),
            ]
        ]
    )


@members_only
async def receipt_photo(update: Update, context: Context) -> None:
    message = update.effective_message
    assert message is not None
    deps, thread = _deps(context), _thread(update)
    attachment = message.photo[-1] if message.photo else message.document
    if attachment is None or _addressed(update, context) is None:
        return
    if (attachment.file_size or 0) > MAX_FILE_BYTES:
        await message.reply_text(msg.TOO_BIG)
        return
    if await _refused(update, context):
        return
    status = await message.reply_text(msg.READING)
    try:
        data = bytes(await (await attachment.get_file()).download_as_bytearray())
        async with deps.vision_lock:
            parse = await asyncio.to_thread(deps.read_receipt, data)
    except Exception:
        logger.exception("could not read receipt")
        await status.edit_text(msg.UNREADABLE)
        return

    draft = ReceiptDraft.from_parse(parse)
    if not draft.items:
        await status.edit_text(msg.NO_FOOD)
        return
    old = await asyncio.to_thread(deps.agent.pending, thread)
    if old is not None and old.message_id is not None:
        await _edit(context, update, old.message_id, old.draft.summary(msg.REPLACED))
    pending = PendingReceipt(key=secrets.token_hex(4), draft=draft, message_id=status.message_id)
    note = msg.RECEIPT_NOTE.format(store=draft.store or "un súper", count=len(draft.items))
    await asyncio.to_thread(deps.agent.set_pending, thread, pending, note=note)
    await status.edit_text(draft.summary(msg.ASK), reply_markup=_buttons(pending.key))


async def _edit(
    context: Context,
    update: Update,
    message_id: int,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    assert update.effective_chat is not None
    await context.bot.edit_message_text(
        text, chat_id=update.effective_chat.id, message_id=message_id, reply_markup=reply_markup
    )


async def _finish(update: Update, context: Context, pending: PendingReceipt, *, save: bool) -> None:
    """Save or drop the pending receipt and update the message that shows it."""
    deps, thread, draft = _deps(context), _thread(update), pending.draft
    await asyncio.to_thread(deps.agent.set_pending, thread, None)  # first: a double tap saves once

    async def show(text: str, buttons: InlineKeyboardMarkup | None = None) -> None:
        if pending.message_id is not None:
            await _edit(context, update, pending.message_id, text, buttons)

    if not save:
        await show(draft.summary(msg.CANCELLED) + _by(update))
        await asyncio.to_thread(deps.agent.set_pending, thread, None, note=msg.CANCELLED_NOTE)
        return
    await show(draft.summary(msg.SAVING))
    hid = await _household(update, context)

    def store() -> AddItemsResult | None:
        with deps.sessions() as session:
            return save_receipt(session, hid, draft, deps.classify)

    try:
        result = await asyncio.to_thread(store)
    except Exception:
        logger.exception("could not save receipt")
        await asyncio.to_thread(deps.agent.set_pending, thread, pending)  # let the user retry
        await show(draft.summary(msg.SAVE_FAILED), _buttons(pending.key))
        return
    if result is None:
        await show(f"{draft.heading()}\n\n{msg.ALREADY_SAVED}")
        await asyncio.to_thread(deps.agent.set_pending, thread, None, note=msg.ALREADY_SAVED_NOTE)
        return
    await show(f"{draft.heading()}\n\n{msg.format_added(result)}{_by(update)}")
    note = msg.SAVED_NOTE.format(count=len(result.items))
    await asyncio.to_thread(deps.agent.set_pending, thread, None, note=note)


@members_only
async def receipt_button(update: Update, context: Context) -> None:
    query = update.callback_query
    assert query is not None
    action, _, key = (query.data or "").partition(":")
    pending = await asyncio.to_thread(_deps(context).agent.pending, _thread(update))
    if pending is None or pending.key != key:
        await query.answer(msg.NOT_PENDING)
        return
    await query.answer()
    await _finish(update, context, pending, save=action == "add")


def _plain(text: str) -> str:
    """Lowercase, no accents or punctuation: "¡Sí!" -> "si"."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return "".join(c for c in text if c.isalnum() or c.isspace()).strip()


# ---------------------------------------------------------------- free text


@members_only
async def text_reply(update: Update, context: Context) -> None:
    """A bare "sí" / "no" answers the pending receipt at once; the rest goes to the agent."""
    message, chat = update.effective_message, update.effective_chat
    assert message is not None and chat is not None
    text = _addressed(update, context)
    if text is None:
        return
    if not text:  # just «@HomeOpsBot»
        await message.reply_text(msg.HELP)
        return
    if len(text) > MAX_TEXT:
        await message.reply_text(msg.TOO_LONG.format(limit=MAX_TEXT))
        return
    deps, thread = _deps(context), _thread(update)
    answer = _plain(text)
    if answer in _YES or answer in _NO:
        pending = await asyncio.to_thread(deps.agent.pending, thread)
        if pending is not None:
            await _finish(update, context, pending, save=answer in _YES)
            return
        if deps.carts is not None:
            cart = await asyncio.to_thread(deps.carts.pending_cart, thread)
            if cart is not None:
                await _finish_cart(update, context, cart, save=answer in _YES)
                return
    if await _refused(update, context):  # after «sí» / «no»: those never reach the model
        return

    hid, speaker = await _member(update, context)
    await context.bot.send_chat_action(chat.id, ChatAction.TYPING)
    try:
        turn = await asyncio.to_thread(deps.agent.chat, thread, hid, text, speaker)
    except Exception:
        logger.exception("agent failed")
        await message.reply_text(msg.AGENT_FAILED)
        return
    new_cart = turn.cart_after if deps.carts is not None and turn.cart_changed else None
    buttons = _cart_buttons(new_cart) if new_cart is not None else None
    shown = await message.reply_text(turn.reply or msg.NO_REPLY, reply_markup=buttons)
    if turn.receipt_changed:
        await _show_receipt_change(update, context, turn)
    if deps.carts is not None and turn.cart_changed:
        await _show_cart_change(update, context, turn, shown.message_id)


async def _show_receipt_change(update: Update, context: Context, turn: Turn) -> None:
    """The agent corrected, saved or dropped the receipt: refresh what the chat shows."""
    assert update.effective_chat is not None
    before, after = turn.before, turn.after
    if before is not None and before.message_id is not None:
        text = before.draft.summary(msg.UPDATED_BELOW if after else msg.CLOSED_BY_TEXT)
        await _edit(context, update, before.message_id, text)
    if after is not None:
        shown = await context.bot.send_message(
            update.effective_chat.id, after.draft.summary(msg.ASK), reply_markup=_buttons(after.key)
        )
        moved = after.model_copy(update={"message_id": shown.message_id})
        await asyncio.to_thread(_deps(context).agent.set_pending, _thread(update), moved)


# -------------------------------------------------------------------- carts


def _cart_buttons(cart: PendingCart) -> InlineKeyboardMarkup:
    rows = [
        [
            InlineKeyboardButton("✅ Aprobar", callback_data=f"cart_ok:{cart.key}"),
            InlineKeyboardButton("❌ Cancelar", callback_data=f"cart_no:{cart.key}"),
        ]
    ]
    if cart.drop:  # a cheaper cart fits the budget
        rows.append(
            [InlineKeyboardButton("✅ Aprobar sin esos", callback_data=f"cart_cheap:{cart.key}")]
        )
    return InlineKeyboardMarkup(rows)


async def _show_cart_change(update: Update, context: Context, turn: Turn, shown_id: int) -> None:
    """The agent made, edited or closed the cart: the old message loses its buttons."""
    carts = _deps(context).carts
    assert carts is not None
    before, after = turn.cart_before, turn.cart_after
    if before is not None and before.message_id is not None:
        text = format_cart(before, msg.UPDATED_BELOW if after else msg.CLOSED_BY_TEXT)
        await _edit(context, update, before.message_id, text)
    if after is not None:  # the reply just sent shows it, with the buttons
        moved = after.model_copy(update={"message_id": shown_id})
        await asyncio.to_thread(carts.set_cart, _thread(update), moved)


async def _finish_cart(
    update: Update, context: Context, pending: PendingCart, *, save: bool, cheaper: bool = False
) -> None:
    """Approve (save) or cancel the pending cart and update the message that shows it.

    `cheaper`: approve it without the lines suggested to fit the budget.
    """
    cart = pending.cheaper() if cheaper and pending.drop else pending
    deps, thread = _deps(context), _thread(update)
    carts = deps.carts
    assert carts is not None
    await asyncio.to_thread(carts.set_cart, thread, None)  # first: a double tap saves once

    async def show(text: str, buttons: InlineKeyboardMarkup | None = None) -> None:
        if cart.message_id is not None:
            await _edit(context, update, cart.message_id, text, buttons)

    if not save:
        await show(format_cart(cart, CART_CANCELLED) + _by(update))
        await asyncio.to_thread(carts.set_cart, thread, None, note=CART_CANCELLED)
        return
    hid = await _household(update, context)

    def store() -> str:
        with deps.sessions() as session:
            return approve_cart(session, hid, cart)

    try:
        saved = await asyncio.to_thread(store)
    except Exception:
        logger.exception("could not save cart")
        # Retry what was being approved (the cheaper cart after «sin esos»); without the
        # cheaper option, which this message no longer explains
        retry = cart.model_copy(update={"drop": []})
        await asyncio.to_thread(carts.set_cart, thread, retry)
        await show(format_cart(retry, msg.CART_SAVE_FAILED), _cart_buttons(retry))
        return
    await show(format_cart(cart, saved) + _by(update))
    await asyncio.to_thread(carts.set_cart, thread, None, note=saved)


@members_only
async def cart_button(update: Update, context: Context) -> None:
    query = update.callback_query
    assert query is not None
    action, _, key = (query.data or "").partition(":")
    carts = _deps(context).carts
    cart = None if carts is None else await asyncio.to_thread(carts.pending_cart, _thread(update))
    if cart is None or cart.key != key:
        await query.answer(msg.CART_NOT_PENDING)
        return
    await query.answer()
    await _finish_cart(
        update, context, cart, save=action != "cart_no", cheaper=action == "cart_cheap"
    )


# -------------------------------------------------------------------- groups


async def chat_moved(update: Update, context: Context) -> None:
    """A group that becomes a supergroup gets a new id: move the household's chat with it,
    and the receipt or cart waiting for ✅ (the chat history the router reads starts afresh).
    """
    message = update.effective_message
    if message is None or not message.migrate_to_chat_id:
        return  # the new group's twin message (migrate_from_chat_id)
    old, new, deps = message.chat_id, message.migrate_to_chat_id, _deps(context)

    def move() -> None:
        with deps.sessions() as session:
            move_chat(session, old=old, new=new)
        before, after = thread_for(old), thread_for(new)
        if receipt := deps.agent.pending(before):
            deps.agent.set_pending(after, receipt)
        if deps.carts is not None and (cart := deps.carts.pending_cart(before)):
            deps.carts.set_cart(after, cart)

    async with deps.chat_lock:
        await asyncio.to_thread(move)


# --------------------------------------------------------------------- app


async def _on_error(update: object, context: Context) -> None:
    logger.error("unhandled error in bot handler", exc_info=context.error)
    # A command that failed (Postgres down) would otherwise answer nothing at all
    message = getattr(update, "effective_message", None)
    if message is not None:
        with suppress(Exception):  # Telegram itself may be what failed
            await message.reply_text(msg.FAILED)


async def _set_commands(app: Application[Any, Any, Any, Any, Any, Any]) -> None:
    await app.bot.set_my_commands(
        [
            BotCommand("despensa", "Lo que hay en casa"),
            BotCommand("caduca", "Lo que caduca pronto"),
            BotCommand("informe", "Los gastos del mes"),
            BotCommand("avisos", "Qué avisos mando y cuándo"),
            BotCommand("ayuda", "Qué sé hacer"),
        ]
    )


def build_app(token: str, deps: Deps) -> Application[Any, Any, Any, Any, Any, Any]:
    app = Application.builder().token(token).post_init(_set_commands).build()
    app.bot_data["deps"] = deps
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler(["ayuda", "help"], help_command))
    app.add_handler(CommandHandler("despensa", pantry))
    app.add_handler(CommandHandler("caduca", expiring))
    app.add_handler(CommandHandler("informe", report))
    app.add_handler(CommandHandler("avisos", notices))
    app.add_handler(CommandHandler("silencio", quiet_hours))
    # New messages only: an edited one would run again («2 yogures» added twice)
    new = filters.UpdateType.MESSAGE
    app.add_handler(MessageHandler(new & (filters.PHOTO | filters.Document.IMAGE), receipt_photo))
    app.add_handler(CallbackQueryHandler(receipt_button, pattern=r"^(add|cancel):"))
    app.add_handler(CallbackQueryHandler(cart_button, pattern=r"^cart_(ok|no|cheap):"))
    app.add_handler(MessageHandler(new & filters.TEXT & ~filters.COMMAND, text_reply))
    app.add_handler(MessageHandler(filters.StatusUpdate.MIGRATE, chat_moved))
    app.add_error_handler(_on_error)
    return app


def postgres_checkpointer(database_url: str) -> Any:
    """LangGraph checkpointer on the app's Postgres; creates its tables on first run."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool
    from sqlalchemy import make_url

    conninfo = make_url(database_url).set(drivername="postgresql")
    pool: ConnectionPool[Any] = ConnectionPool(
        conninfo.render_as_string(hide_password=False),
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    saver = PostgresSaver(pool)
    saver.setup()
    return saver


def main() -> int:
    from homeops.agents.inventory import InventoryAgent
    from homeops.agents.meals import MealsAgent
    from homeops.config import get_settings
    from homeops.db import session_scope
    from homeops.graph import HomeOps
    from homeops.llm import get_chat_model
    from homeops.providers import MercadonaProvider
    from homeops.tools.expiry import llm_classifier
    from homeops.vision.receipt import parse_receipt

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per poll otherwise
    if settings.telegram_bot_token is None:
        print("TELEGRAM_BOT_TOKEN is not set in .env (get one from @BotFather).")
        return 1
    if not settings.telegram_allowed_users:
        print("TELEGRAM_ALLOWED_USERS is empty in .env: nobody could use the bot.")
        return 1

    classify = llm_classifier()
    model = get_chat_model()
    agent = HomeOps(
        model,
        InventoryAgent(model, session_scope, classify=classify),
        MealsAgent(model, session_scope, stores=lambda session: [MercadonaProvider(session)]),
        FinanceAgent(model, session_scope),
        checkpointer=postgres_checkpointer(settings.database_url),
    )
    deps = Deps(
        allowed_users=frozenset(settings.telegram_allowed_users),
        read_receipt=lambda image: parse_receipt(image),
        sessions=session_scope,
        agent=agent,
        classify=classify,
        carts=agent,
    )
    app = build_app(settings.telegram_bot_token.get_secret_value(), deps)
    from homeops.bot.jobs import schedule  # here: jobs.py imports this module

    schedule(app)
    print(f"HomeOps bot running for {len(deps.allowed_users)} user(s). Ctrl+C to stop.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)
    return 0
