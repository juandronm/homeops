"""What the Postgres checkpointer keeps (receipts, meals chats) outlives the process."""

import pytest
from sqlalchemy import URL
from sqlalchemy.orm import Session

from homeops.agents.finance import FinanceAgent
from homeops.agents.inventory import InventoryAgent
from homeops.agents.meals import MealsAgent
from homeops.bot.app import postgres_checkpointer
from tests.agents.test_inventory_agent import _receipt, hid, reuse
from tests.fake_llm import ScriptedModel

pytestmark = pytest.mark.db
__all__ = ["hid"]  # fixture


def test_pending_receipt_survives_a_restart(db_url: URL, session: Session) -> None:
    url = db_url.render_as_string(hide_password=False)
    before = InventoryAgent(
        ScriptedModel.replying(), reuse(session), checkpointer=postgres_checkpointer(url)
    )
    before.set_pending("telegram:1", _receipt(), note="He leído un ticket.")

    # A new pool and saver, as after restarting the bot
    after = InventoryAgent(
        ScriptedModel.replying(), reuse(session), checkpointer=postgres_checkpointer(url)
    )

    pending = after.pending("telegram:1")
    assert pending is not None and pending.key == "abc"
    assert [i.name for i in pending.draft.items] == ["Leche entera", "Cerveza lata"]
    assert after.pending("telegram:2") is None


def test_supervisor_reads_threads_saved_before_it_existed(db_url: URL, session: Session) -> None:
    """Phase 1 chats in Postgres keep their pending receipt under the Phase 2 supervisor."""
    from homeops.graph import HomeOps

    url = db_url.render_as_string(hide_password=False)
    old = InventoryAgent(
        ScriptedModel.replying(), reuse(session), checkpointer=postgres_checkpointer(url)
    )
    old.set_pending("telegram:3", _receipt(), note="He leído un ticket.")

    model = ScriptedModel.replying()
    homeops = HomeOps(
        model,
        InventoryAgent(model, reuse(session)),
        MealsAgent(model, reuse(session)),
        FinanceAgent(model, reuse(session)),
        checkpointer=postgres_checkpointer(url),
    )

    pending = homeops.pending("telegram:3")
    assert pending is not None and pending.key == "abc"


def test_a_meals_conversation_survives_a_restart(db_url: URL, session: Session, hid: int) -> None:
    from homeops.graph import HomeOps

    url = db_url.render_as_string(hide_password=False)

    def homeops(model: ScriptedModel) -> HomeOps:
        # A new pool and saver each time, as after restarting the bot
        return HomeOps(
            model,
            InventoryAgent(model, reuse(session)),
            MealsAgent(model, reuse(session)),
            FinanceAgent(model, reuse(session)),
            checkpointer=postgres_checkpointer(url),
        )

    first = homeops(ScriptedModel.replying('{"agent": "meals"}', "Pronto.", "Pronto, de verdad."))
    first.chat("telegram:4", hid, "¿Qué ceno hoy?")

    model = ScriptedModel.replying('{"agent": "meals"}', "Vale.", "Vale, de verdad.")
    after = homeops(model)
    after.chat("telegram:4", hid, "¿y mañana?")

    router = model.seen[0]
    assert "answered just before: meals" in router[0].text
    assert router[1].text.splitlines()[:2] == [
        "user: ¿Qué ceno hoy?",
        "assistant: Pronto, de verdad.",
    ]
    meals_prompt = [m.text for m in model.seen[1]]
    assert "¿Qué ceno hoy?" in meals_prompt and "¿y mañana?" in meals_prompt
