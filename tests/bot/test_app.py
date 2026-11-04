"""How the bot's handlers are wired: which Telegram updates reach them."""

from datetime import datetime
from typing import Any

from telegram import Chat, Message, Update, User
from telegram.ext import MessageHandler

from homeops.bot import app, jobs


def _update(*, edited: bool) -> Update:
    message = Message(
        1, datetime.now(), Chat(1, "private"), from_user=User(1, "Ana", False), text="2 yogures"
    )
    return Update(1, edited_message=message) if edited else Update(1, message=message)


def test_edited_messages_do_not_run_again() -> None:
    deps: Any = None  # never called: only the wiring is checked
    bot = app.build_app("123:abc", deps)
    text = next(
        h for h in bot.handlers[0] if isinstance(h, MessageHandler) and h.callback is app.text_reply
    )

    assert text.check_update(_update(edited=False))
    assert not text.check_update(_update(edited=True))


def test_three_jobs_are_scheduled() -> None:
    deps: Any = None
    bot = app.build_app("123:abc", deps)
    jobs.schedule(bot)
    assert bot.job_queue is not None
    names = {j.name for j in bot.job_queue.scheduler.get_jobs()}
    assert names == {"expiry_alert", "sunday_plan", "budget_digest"}
    # a run missed while the laptop slept still goes out when it wakes
    assert {j.misfire_grace_time for j in bot.job_queue.scheduler.get_jobs()} == {3 * 3600}
