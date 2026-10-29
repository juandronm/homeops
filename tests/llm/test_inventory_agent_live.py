"""The real model drives the inventory agent end to end (the full set is the benchmark)."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.agents.inventory import InventoryAgent
from homeops.db import Household, Location, PantryItem, Unit
from homeops.llm import get_chat_model
from homeops.tools.pantry import AddItemsArgs, NewItem, add_items
from tests.agents.test_inventory_agent import reuse

pytestmark = [pytest.mark.llm, pytest.mark.db]


def test_use_up_and_ask(session: Session) -> None:
    household = Household(name="Casa")
    session.add(household)
    session.flush()
    add_items(
        session,
        household.id,
        AddItemsArgs(
            items=[
                NewItem(name="Yogur natural", quantity=4, unit=Unit.UNIT),
                NewItem(name="Huevos", quantity=12, unit=Unit.UNIT),
            ],
            location=Location.FRIDGE,
        ),
    )
    agent = InventoryAgent(
        get_chat_model(callbacks=[]), reuse(session), checkpointer=InMemorySaver()
    )

    agent.chat("t", household.id, "me he comido 2 yogures")
    answer = agent.chat("t", household.id, "¿tengo huevos?")

    yogurt = session.scalars(select(PantryItem).where(PantryItem.name == "Yogur natural")).one()
    assert float(yogurt.quantity) == 2
    assert "12" in answer.reply
