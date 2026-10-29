"""A pending receipt kept by the Postgres checkpointer outlives the process that stored it."""

import pytest
from sqlalchemy import URL
from sqlalchemy.orm import Session

from homeops.agents.inventory import InventoryAgent
from homeops.bot.app import postgres_checkpointer
from tests.agents.test_inventory_agent import _receipt, reuse
from tests.fake_llm import ScriptedModel

pytestmark = pytest.mark.db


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
