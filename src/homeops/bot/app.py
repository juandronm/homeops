"""Telegram bot: receipt photo -> draft -> ✅ -> pantry, plus pantry commands.

Long polling, so it runs on this PC with no public URL or open port:

    uv run python -m homeops.bot

Handlers stay thin: the work is done by `parse_receipt`, `ReceiptDraft` and
the pantry tools, all sync, so they run in a thread (`asyncio.to_thread`).
Pending drafts live in memory (`chat_data`) and are lost on restart; the
inventory agent (step 6) keeps them in its conversation state instead.
"""

import asyncio
import logging
import secrets
import unicodedata
from collections.abc import Callable, Coroutine
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

from sqlalchemy.orm import Session
from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from homeops.bot import messages as msg
from homeops.bot.households import household_for
from homeops.tools.expiry import Classifier
from homeops.tools.pantry import (
    AddItemsResult,
    GetExpiringArgs,
    ListPantryArgs,
    add_items,
    get_expiring,
    list_pantry,
)
from homeops.vision.draft import ReceiptDraft
from homeops.vision.receipt import ReceiptParse

logger = logging.getLogger(__name__)

Context = ContextTypes.DEFAULT_TYPE
Handler = Callable[[Update, Context], Coroutine[Any, Any, None]]

YES = {"si", "sí", "vale", "ok", "okay", "dale", "añadelo", "anadelo", "guardalo", "yes"}
NO = {"no", "cancela", "cancelar", "nada", "olvidalo"}


@dataclass
class Deps:
    """What the handlers need from the rest of HomeOps; tests pass fakes."""

    allowed_users: frozenset[int]
    read_receipt: Callable[[bytes], ReceiptParse]
    sessions: Callable[[], AbstractContextManager[Session]]
    classify: Classifier | None = None
    # One receipt at a time: two photos at once would fight over the GPU
    vision_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class Pending:
    """A draft waiting for ✅, and the message that shows it."""

    draft: ReceiptDraft
    chat_id: int
    message_id: int


def _deps(context: Context) -> Deps:
    deps: Deps = context.bot_data["deps"]
    return deps


def _pending(context: Context) -> dict[str, Pending]:
    assert context.chat_data is not None
    drafts: dict[str, Pending] = context.chat_data.setdefault("drafts", {})
    return drafts


def members_only(handler: Handler) -> Handler:
    """Answer only allowed users; tell anyone else their id so they can be added."""

    @wraps(handler)
    async def guarded(update: Update, context: Context) -> None:
        user = update.effective_user
        if user is not None and user.id in _deps(context).allowed_users:
            await handler(update, context)
            return
        logger.warning("ignored update from user %s", user.id if user else None)
        if update.callback_query is not None:
            await update.callback_query.answer("🔒")
        elif update.effective_message is not None and user is not None:
            await update.effective_message.reply_text(msg.DENIED.format(user_id=user.id))

    return guarded


async def _household(update: Update, context: Context) -> int:
    user, chat = update.effective_user, update.effective_chat
    assert user is not None and chat is not None
    sessions = _deps(context).sessions

    def link() -> int:
        with sessions() as session:
            return household_for(
                session, user_id=user.id, chat_id=chat.id, name=user.full_name or str(user.id)
            )

    return await asyncio.to_thread(link)


# ------------------------------------------------------------------ commands


@members_only
async def start(update: Update, context: Context) -> None:
    await _household(update, context)
    assert update.effective_message is not None
    await update.effective_message.reply_text(msg.WELCOME)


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

    assert update.effective_message is not None
    await update.effective_message.reply_text(await asyncio.to_thread(read))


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

    assert update.effective_message is not None
    await update.effective_message.reply_text(await asyncio.to_thread(read))


# ------------------------------------------------------------------ receipts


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
    deps = _deps(context)
    attachment = message.photo[-1] if message.photo else message.document
    if attachment is None:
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
    key = secrets.token_hex(4)
    _pending(context)[key] = Pending(draft, status.chat_id, status.message_id)
    await status.edit_text(draft.summary(msg.ASK), reply_markup=_buttons(key))


async def _finish(update: Update, context: Context, key: str, *, save: bool) -> None:
    """Save or drop a pending draft and update the message that shows it."""
    pending = _pending(context).pop(key, None)  # pop first: a double tap saves once
    if pending is None:
        return
    draft = pending.draft

    async def show(text: str) -> None:
        await context.bot.edit_message_text(
            text, chat_id=pending.chat_id, message_id=pending.message_id
        )

    if not save:
        await show(draft.summary(msg.CANCELLED))
        return
    await show(draft.summary(msg.SAVING))
    hid = await _household(update, context)
    deps = _deps(context)

    def store() -> AddItemsResult:
        with deps.sessions() as session:
            return add_items(session, hid, draft.to_add_items(), classify=deps.classify)

    try:
        result = await asyncio.to_thread(store)
    except Exception:
        logger.exception("could not save receipt")
        _pending(context)[key] = pending  # let the user try again
        await context.bot.edit_message_text(
            draft.summary(msg.SAVE_FAILED),
            chat_id=pending.chat_id,
            message_id=pending.message_id,
            reply_markup=_buttons(key),
        )
        return
    await show(f"{draft.heading()}\n\n{msg.format_added(result)}")


@members_only
async def receipt_button(update: Update, context: Context) -> None:
    query = update.callback_query
    assert query is not None
    action, _, key = (query.data or "").partition(":")
    if key not in _pending(context):
        await query.answer(msg.NOT_PENDING)
        return
    await query.answer()
    await _finish(update, context, key, save=action == "add")


def _plain(text: str) -> str:
    """Lowercase, no accents or punctuation: "¡Sí!" -> "si"."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return "".join(c for c in text if c.isalnum() or c.isspace()).strip()


@members_only
async def text_reply(update: Update, context: Context) -> None:
    """ "sí" / "no" answer the latest pending receipt; anything else gets help."""
    message = update.effective_message
    assert message is not None and message.text is not None
    answer = _plain(message.text)
    is_yes, is_no = answer in {_plain(w) for w in YES}, answer in {_plain(w) for w in NO}
    if not (is_yes or is_no):
        await message.reply_text(msg.NOT_UNDERSTOOD)
        return
    pending = _pending(context)
    if not pending:
        await message.reply_text(msg.NOTHING_PENDING)
        return
    latest = next(reversed(pending))
    await _finish(update, context, latest, save=is_yes)


# --------------------------------------------------------------------- app


async def _on_error(update: object, context: Context) -> None:
    logger.error("unhandled error in bot handler", exc_info=context.error)


async def _set_commands(app: Application[Any, Any, Any, Any, Any, Any]) -> None:
    await app.bot.set_my_commands(
        [
            BotCommand("despensa", "Lo que hay en casa"),
            BotCommand("caduca", "Lo que caduca pronto"),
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
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, receipt_photo))
    app.add_handler(CallbackQueryHandler(receipt_button, pattern=r"^(add|cancel):"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_reply))
    app.add_error_handler(_on_error)
    return app


def main() -> int:
    from homeops.config import get_settings
    from homeops.db import session_scope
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

    deps = Deps(
        allowed_users=frozenset(settings.telegram_allowed_users),
        read_receipt=lambda image: parse_receipt(image),
        sessions=session_scope,
        classify=llm_classifier(),
    )
    app = build_app(settings.telegram_bot_token.get_secret_value(), deps)
    print(f"HomeOps bot running for {len(deps.allowed_users)} user(s). Ctrl+C to stop.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)
    return 0
