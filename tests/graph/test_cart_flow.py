"""Shopping cart through the supervisor: price the list, correct it, approve it."""

from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.agents.inventory import InventoryAgent
from homeops.agents.meals import MealsAgent
from homeops.db import Cart, MealPlan
from homeops.graph import HomeOps
from homeops.providers import MockPriceProvider
from homeops.tools.pantry import household_today
from tests.agents.test_inventory_agent import hid, reuse
from tests.fake_llm import ScriptedModel, call, tools

__all__ = ["hid"]  # fixture

pytestmark = pytest.mark.db
THREAD = "telegram:1"


def _plan(session: Session, hid: int) -> None:
    today = household_today(session, hid).isoformat()
    dish = {"name": "Arroz con leche", "ingredients": ["leche entera", "arroz redondo"]}
    session.add(
        MealPlan(
            household_id=hid,
            week_start=today,
            days=[{"date": today, "lunch": dish, "dinner": dish}],
        )
    )
    session.flush()


def _homeops(model: ScriptedModel, session: Session) -> HomeOps:
    def stores(_: Session) -> list[MockPriceProvider]:
        return [MockPriceProvider("mercadona"), MockPriceProvider("dia")]

    sessions = reuse(session)
    return HomeOps(
        model,
        InventoryAgent(model, sessions),
        MealsAgent(model, sessions, stores=stores),
        checkpointer=InMemorySaver(),
    )


def test_price_correct_and_approve_a_cart(session: Session, hid: int) -> None:
    _plan(session, hid)
    model = ScriptedModel.replying(
        '{"agent": "meals"}',
        # Each mock search finds one product named like the item: no model pick needed
        tools(call("price_shopping_list")),
        # A cart is pending: no routing call, straight to meals
        tools(call("cart_remove_line", number=1)),
        tools(call("cart_confirm")),
    )
    homeops = _homeops(model, session)

    priced = homeops.chat(THREAD, hid, "prepara la compra")
    assert priced.cart_changed and priced.cart_after is not None
    assert [line.name for line in priced.cart_after.lines] == ["Arroz redondo", "Leche entera"]
    assert priced.reply.startswith("🛒 Compra: 2,24 € en Dia")  # Dia is cheaper on both
    assert "price_shopping_list" in model.bound[0] and "cart_confirm" not in model.bound[0]

    fixed = homeops.chat(THREAD, hid, "quita el 1")
    assert fixed.cart_after is not None and fixed.cart_after.version == 1
    assert [line.name for line in fixed.cart_after.lines] == ["Leche entera"]
    assert "cart_remove_line" in model.bound[-1]  # cart tools offered while it waits

    approved = homeops.chat(THREAD, hid, "vale, apruébala")
    assert approved.reply.startswith("✅ Compra aprobada: 0,95 €")
    assert approved.cart_after is None and homeops.pending_cart(THREAD) is None
    saved = session.scalars(select(Cart).where(Cart.household_id == hid)).one()
    assert saved.total == Decimal("0.95") and saved.lines[0]["name"] == "Leche entera"


def test_no_plan_means_no_cart(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(
        '{"agent": "meals"}',
        tools(call("price_shopping_list")),
        "Aún no hay menú. ¿Te preparo uno?",
    )

    turn = _homeops(model, session).chat(THREAD, hid, "prepara la compra")

    assert turn.reply == "Aún no hay menú. ¿Te preparo uno?" and turn.cart_after is None


def test_without_stores_the_price_tool_is_not_offered(session: Session, hid: int) -> None:
    model = ScriptedModel.replying('{"agent": "meals"}', "No sé precios.", "No sé precios.")
    sessions = reuse(session)
    homeops = HomeOps(
        model,
        InventoryAgent(model, sessions),
        MealsAgent(model, sessions),
        checkpointer=InMemorySaver(),
    )

    homeops.chat(THREAD, hid, "prepara la compra")

    assert "price_shopping_list" not in model.bound[0]
