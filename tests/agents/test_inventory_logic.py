"""Inventory agent pieces that need neither a model nor a database."""

from datetime import date

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from homeops.agents.inventory import PendingReceipt, Turn, ground, recent, system_prompt
from homeops.db.models import Unit
from homeops.vision.draft import DraftItem, ReceiptDraft


def _pending(version: int = 0) -> PendingReceipt:
    draft = ReceiptDraft(
        store="Lidl",
        purchase_date=None,
        total=None,
        lines_sum=0,
        totals_match=None,
        items=[DraftItem(name="Leche entera", quantity=6, unit=Unit.L)],
    )
    return PendingReceipt(key="k", version=version, draft=draft)


def test_ground_drops_places_and_dates_the_user_did_not_say() -> None:
    args = {
        "location": "pantry",
        "purchased_at": "2026-10-29",
        "items": [{"name": "huevos", "quantity": 6, "unit": "unit", "expires_at": "2026-11-10"}],
    }

    assert ground("add_items", args, "He comprado 6 huevos") == {
        "items": [{"name": "huevos", "quantity": 6, "unit": "unit"}]
    }
    said = "Mete el pollo en el congelador, caduca el 3/11"
    kept = ground("add_items", {"items": [{"location": "freezer", "expires_at": "x"}]}, said)
    assert kept == {"items": [{"location": "freezer", "expires_at": "x"}]}
    assert args["location"] == "pantry"  # the original is not modified


def test_ground_reads_quantity_zero_as_all_of_it() -> None:
    args = {"name": "huevos", "quantity": 0, "unit": "unit"}

    assert ground("consume_item", args, "Se acabaron los huevos") == {"name": "huevos"}
    assert ground("consume_item", {"name": "arroz", "quantity": 200}, "") == {
        "name": "arroz",
        "quantity": 200,
    }


def test_recent_never_starts_inside_a_tool_exchange() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("a"),
        AIMessage("", tool_calls=[{"name": "list_pantry", "args": {}, "id": "1"}]),
        ToolMessage("[]", tool_call_id="1"),
        AIMessage("nada"),
        HumanMessage("b"),
        AIMessage("vale"),
    ]

    assert recent(messages, 2) == messages[4:]
    assert recent(messages, 3) == messages  # "nada" is mid-turn: widened back to "a"
    assert recent(messages, 100) == messages


def test_system_prompt_lists_the_receipt_only_while_one_is_pending() -> None:
    today = date(2026, 10, 29)

    assert "jueves" in system_prompt(today, None)
    assert "receipt" not in system_prompt(today, None).lower()
    assert "1. Leche entera: 6 l" in system_prompt(today, _pending())


def test_turn_notices_receipt_changes() -> None:
    assert not Turn("", None, None).receipt_changed
    assert not Turn("", _pending(), _pending()).receipt_changed
    assert Turn("", _pending(), _pending(version=1)).receipt_changed
    assert Turn("", _pending(), None).receipt_changed
