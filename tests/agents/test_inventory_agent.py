"""The inventory agent graph with a scripted model and real Postgres."""

import json
from contextlib import AbstractContextManager, nullcontext

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.agents.inventory import (
    NO_TOOL_NUDGE,
    RECEIPT_TOOLS,
    InventoryAgent,
    PendingReceipt,
    Sessions,
)
from homeops.db import Household, Location, PantryItem, Unit
from homeops.tools.pantry import AddItemsArgs, NewItem, add_items
from homeops.vision.draft import DraftItem, ReceiptDraft
from tests.fake_llm import ScriptedModel, call, tools

pytestmark = pytest.mark.db


def reuse(session: Session) -> Sessions:
    def open_session() -> AbstractContextManager[Session]:
        return nullcontext(session)

    return open_session


@pytest.fixture
def hid(session: Session) -> int:
    household = Household(name="Casa")
    session.add(household)
    session.flush()
    add_items(
        session,
        household.id,
        AddItemsArgs(
            items=[
                NewItem(name="Yogur natural", quantity=4, unit=Unit.UNIT),
                NewItem(name="Pechuga de pollo", quantity=0.5, unit=Unit.KG),
            ],
            location=Location.FRIDGE,
        ),
    )
    return household.id


def _stock(session: Session, hid: int) -> dict[str, float]:
    rows = session.scalars(select(PantryItem).where(PantryItem.household_id == hid))
    return {r.name: float(r.quantity) for r in rows}


def _agent(
    session: Session, model: ScriptedModel, saver: InMemorySaver | None = None
) -> InventoryAgent:
    return InventoryAgent(model, reuse(session), checkpointer=saver or InMemorySaver())


def _receipt() -> PendingReceipt:
    draft = ReceiptDraft(
        store="Mercadona",
        purchase_date=None,
        total=None,
        lines_sum=0,
        totals_match=None,
        items=[
            DraftItem(name="Leche entera", quantity=6, unit=Unit.L),
            DraftItem(name="Cerveza lata", quantity=1980, unit=Unit.ML),
        ],
    )
    return PendingReceipt(key="abc", draft=draft)


def _tool_results(agent: InventoryAgent, thread: str) -> list[dict[str, object]]:
    messages = agent.graph.get_state(agent._config(thread)).values["messages"]
    return [json.loads(m.text) for m in messages if isinstance(m, ToolMessage)]


def test_tool_call_changes_the_pantry_and_the_model_sees_the_result(
    session: Session, hid: int
) -> None:
    model = ScriptedModel.replying(
        tools(call("consume_item", name="yogur", quantity=2, unit="unit")), "Quedan 2 yogures."
    )
    agent = _agent(session, model)

    turn = agent.chat("t", hid, "me he comido 2 yogures")

    assert turn.reply == "Quedan 2 yogures."
    assert _stock(session, hid)["Yogur natural"] == 2
    [result] = _tool_results(agent, "t")
    assert result["status"] == "consumed"
    remaining = result["remaining"]
    assert isinstance(remaining, list)
    [row] = remaining
    # Brief rows, which the small model reads best: no ids or flags
    assert set(row) == {"name", "amount", "where", "expires"}
    assert (row["name"], row["amount"], row["where"]) == ("Yogur natural", "2 unit", "fridge")
    assert "receipt_confirm" not in model.bound[0]  # no receipt, no receipt tools


def test_a_reply_without_any_tool_call_gets_one_more_chance(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(
        "Anotado, has gastado el pollo.",  # claims a change, but no tool ran
        tools(call("consume_item", name="pollo")),
        "Has gastado la pechuga de pollo.",
    )
    agent = _agent(session, model)

    turn = agent.chat("t", hid, "he usado el pollo")

    assert turn.reply == "Has gastado la pechuga de pollo."
    assert "Pechuga de pollo" not in _stock(session, hid)
    nudge = model.seen[1][-1]
    assert isinstance(nudge, HumanMessage) and nudge.text == NO_TOOL_NUDGE
    # The nudge is only shown to the model, never stored in the conversation
    stored = agent.graph.get_state(agent._config("t")).values["messages"]
    assert all(m.text != NO_TOOL_NUDGE for m in stored)


def test_a_stock_question_still_without_a_tool_is_looked_up_by_code(
    session: Session, hid: int
) -> None:
    model = ScriptedModel.replying(
        "No tienes yogures.",  # read off the pending receipt, twice
        "No tienes yogures.",
        "Te quedan 4 yogures naturales.",
    )
    agent = _agent(session, model)
    agent.set_pending("t", _receipt())

    turn = agent.chat("t", hid, "¿tengo yogures?")

    assert turn.reply == "Te quedan 4 yogures naturales."
    [result] = _tool_results(agent, "t")
    assert result["count"] == 1


def test_one_unit_of_a_weighed_item_means_the_whole_pack(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(
        tools(call("consume_item", name="pechuga de pollo", quantity=1, unit="unit")), "Hecho."
    )

    _agent(session, model).chat("t", hid, "he usado la pechuga de pollo para la cena")

    assert "Pechuga de pollo" not in _stock(session, hid)


def test_invalid_arguments_go_back_to_the_model(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(
        tools(call("get_expiring", days=-3)), tools(call("get_expiring", days=3)), "Nada."
    )
    agent = _agent(session, model)

    agent.chat("t", hid, "¿qué caduca?")

    first, second = _tool_results(agent, "t")
    assert first["error"] == "invalid arguments"
    assert second["count"] == 1  # the chicken: estimated to last 2 days


def test_receipt_corrections_then_confirm(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(
        tools(call("receipt_remove_line", number=2)),
        "Quitada la cerveza.",
        tools(call("receipt_update_line", number=1, quantity=4)),
        "Son 4 l.",
        tools(call("receipt_confirm")),
        "Guardado.",
    )
    agent = _agent(session, model)
    agent.set_pending("t", _receipt())

    removed = agent.chat("t", hid, "quita la cerveza")
    assert removed.receipt_changed and removed.after is not None
    assert [i.name for i in removed.after.draft.items] == ["Leche entera"]
    assert set(RECEIPT_TOOLS) <= set(model.bound[0])
    assert "1. Leche entera: 6 l" in model.seen[0][0].text  # the system prompt lists it

    updated = agent.chat("t", hid, "la leche son 4")
    assert updated.after is not None and updated.after.version == 2
    assert updated.after.draft.items[0].quantity == 4

    saved = agent.chat("t", hid, "vale, guárdalo")
    assert saved.after is None and agent.pending("t") is None
    assert _stock(session, hid)["Leche entera"] == 4
    assert "Cerveza lata" not in _stock(session, hid)


def test_a_failing_tool_does_not_undo_a_saved_receipt(
    session: Session, hid: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database went away")

    monkeypatch.setattr("homeops.agents.inventory.consume_item", broken)
    model = ScriptedModel.replying(
        tools(call("receipt_confirm"), call("consume_item", name="yogur")),
        "Guardado; el yogur no lo he podido apuntar.",
    )
    agent = _agent(session, model)
    agent.set_pending("t", _receipt())

    turn = agent.chat("t", hid, "guárdalo y me he comido un yogur")

    assert turn.reply.startswith("Guardado")
    assert agent.pending("t") is None  # a second «sí» cannot save it again
    assert _stock(session, hid)["Leche entera"] == 6
    saved, failed = _tool_results(agent, "t")
    assert saved["status"] == "saved"
    assert "consume_item failed" in str(failed["error"])


def test_receipt_line_that_does_not_exist(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(tools(call("receipt_remove_line", number=9)), "No hay línea 9.")
    agent = _agent(session, model)
    agent.set_pending("t", _receipt())

    turn = agent.chat("t", hid, "quita el 9")

    assert not turn.receipt_changed
    [result] = _tool_results(agent, "t")
    assert "no item 9" in str(result["error"])


def test_pending_receipt_and_notes_survive_a_new_agent(session: Session, hid: int) -> None:
    saver = InMemorySaver()  # the bot uses Postgres; same interface
    first = _agent(session, ScriptedModel.replying(), saver)
    first.set_pending("t", _receipt(), note="He leído un ticket de Mercadona.")

    restarted = _agent(session, ScriptedModel.replying(), saver)

    pending = restarted.pending("t")
    assert pending is not None and pending.key == "abc"
    [note] = restarted.graph.get_state(restarted._config("t")).values["messages"]
    assert isinstance(note, AIMessage) and note.text == "He leído un ticket de Mercadona."
