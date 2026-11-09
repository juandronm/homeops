"""How the bot's handlers are wired: which Telegram updates reach them."""

from collections.abc import Callable, Iterator
from datetime import datetime
from typing import Any

import pytest
from telegram import Chat, Message, Update, User
from telegram.ext import MessageHandler

from homeops.bot import app, jobs
from homeops.config import get_settings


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


@pytest.fixture
def jobs_now(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], None]]:
    """Set HOMEOPS_JOBS_NOW over whatever the real .env says."""

    def set_to(value: str) -> None:
        monkeypatch.setenv("HOMEOPS_JOBS_NOW", value)
        get_settings.cache_clear()

    yield set_to
    get_settings.cache_clear()  # don't leak this value to other tests


def _scheduled() -> list[Any]:
    deps: Any = None
    bot = app.build_app("123:abc", deps)
    jobs.schedule(bot)
    assert bot.job_queue is not None
    return list(bot.job_queue.scheduler.get_jobs())


def test_the_jobs_are_scheduled(jobs_now: Callable[[str], None]) -> None:
    jobs_now("0")
    scheduled = {j.name: j for j in _scheduled()}
    daily_jobs = ("expiry_alert", "sunday_plan", "budget_digest", "price_sync", "low_stock_alert")
    assert set(scheduled) == {*daily_jobs, "catch_up"}
    # a run missed while the laptop slept still goes out when it wakes
    daily = [scheduled[n] for n in daily_jobs]
    assert {j.misfire_grace_time for j in daily} == {3 * 3600}


def test_jobs_now_also_runs_them_at_start(jobs_now: Callable[[str], None]) -> None:
    jobs_now("1")
    names = {j.name for j in _scheduled()}
    assert {"expiry_alert_now", "sunday_plan_now", "budget_digest_now"} <= names
