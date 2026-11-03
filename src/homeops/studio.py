"""The HomeOps graph for LangGraph Studio (`uv run langgraph dev`, see langgraph.json).

Same supervisor and agents as the bot, but without the Postgres checkpointer:
the dev server brings its own (in memory). Pass the household in the run's
context, e.g. {"household_id": 1}. The tools change the real pantry.
"""

from typing import Any

from homeops.agents.finance import FinanceAgent
from homeops.agents.inventory import InventoryAgent
from homeops.agents.meals import MealsAgent
from homeops.db import session_scope
from homeops.graph import HomeOps
from homeops.llm import get_chat_model
from homeops.providers import MercadonaProvider
from homeops.tools.expiry import llm_classifier


def make_graph() -> Any:
    model = get_chat_model()
    inventory = InventoryAgent(model, session_scope, classify=llm_classifier())
    meals = MealsAgent(model, session_scope, stores=lambda session: [MercadonaProvider(session)])
    return HomeOps(model, inventory, meals, FinanceAgent(model, session_scope)).graph


graph = make_graph()
