"""Shopping cart through the supervisor: price the list, correct it, approve it."""

from decimal import Decimal

import pytest
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.agents.finance import FinanceAgent
from homeops.agents.inventory import InventoryAgent
from homeops.agents.meals import MealsAgent
from homeops.db import Budget, Cart, MealPlan
from homeops.graph import HomeOps
from homeops.providers import MockPriceProvider
from homeops.tools.pantry import household_today
from tests.agents.test_inventory_agent import _stock, hid, reuse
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
        FinanceAgent(model, sessions),
        checkpointer=InMemorySaver(),
    )


def test_price_correct_and_approve_a_cart(session: Session, hid: int) -> None:
    _plan(session, hid)
    model = ScriptedModel.replying(
        '{"agent": "meals"}',
        # Each mock search finds one product named like the item: no model pick needed
        tools(call("price_shopping_list")),
        '{"agent": "meals"}',  # the router is told a cart is waiting
        tools(call("cart_remove_line", number=1)),
        '{"agent": "meals"}',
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
    router = model.seen[2][0]
    assert isinstance(router, SystemMessage) and "shopping cart is waiting" in router.text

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
        FinanceAgent(model, sessions),
        checkpointer=InMemorySaver(),
    )

    homeops.chat(THREAD, hid, "prepara la compra")

    assert "price_shopping_list" not in model.bound[0]


def test_pantry_messages_still_reach_inventory_while_a_cart_waits(
    session: Session, hid: int
) -> None:
    _plan(session, hid)
    model = ScriptedModel.replying(
        '{"agent": "meals"}',
        tools(call("price_shopping_list")),
        '{"agent": "inventory"}',  # not forced to meals: the meals agent has no pantry tools
        tools(call("consume_item", name="yogur", quantity=2, unit="unit")),
        "Quedan 2 yogures.",
    )
    homeops = _homeops(model, session)
    homeops.chat(THREAD, hid, "prepara la compra")

    turn = homeops.chat(THREAD, hid, "me he comido 2 yogures")

    assert turn.reply == "Quedan 2 yogures." and _stock(session, hid)["Yogur natural"] == 2
    assert homeops.pending_cart(THREAD) is not None  # the cart still waits


def test_a_failing_tool_after_approving_does_not_save_the_cart_twice(
    session: Session, hid: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise ConnectionError("Ollama went away")

    _plan(session, hid)
    monkeypatch.setattr("homeops.agents.meals.plan_week", broken)
    model = ScriptedModel.replying(
        '{"agent": "meals"}',
        tools(call("price_shopping_list")),
        '{"agent": "meals"}',
        tools(call("cart_confirm"), call("plan_week")),
    )
    homeops = _homeops(model, session)
    homeops.chat(THREAD, hid, "prepara la compra")

    turn = homeops.chat(THREAD, hid, "apruébala y planifica la semana")

    assert turn.reply.startswith("✅ Compra aprobada")
    assert homeops.pending_cart(THREAD) is None  # a later «sí» cannot save it again
    assert len(session.scalars(select(Cart)).all()) == 1


def test_an_over_budget_cart_is_flagged_until_it_fits(session: Session, hid: int) -> None:
    _plan(session, hid)
    month = household_today(session, hid).replace(day=1)
    session.add(Budget(household_id=hid, month=month, amount=Decimal("1.00")))
    model = ScriptedModel.replying(
        '{"agent": "meals"}',
        tools(call("price_shopping_list")),
        '{"agent": "meals"}',
        tools(call("cart_remove_line", number=1)),
        '{"agent": "meals"}',
        tools(call("cart_confirm")),
    )
    homeops = _homeops(model, session)

    priced = homeops.chat(THREAD, hid, "prepara la compra")  # 2,24 € against 1,00 €
    assert "con esta compra llevarías 2,24 € de 1,00 € (1,24 € de más)." in priced.reply
    assert priced.reply.endswith("«quita el 3».")  # still asks: a warning, not a block

    fixed = homeops.chat(THREAD, hid, "quita el 1")  # 0,95 € now fits
    assert "⚠️" not in fixed.reply

    approved = homeops.chat(THREAD, hid, "vale, apruébala")
    assert approved.reply.startswith("✅ Compra aprobada: 0,95 €") and "⚠️" not in approved.reply


def test_the_cheaper_cart_can_be_approved_in_chat(session: Session, hid: int) -> None:
    _plan(session, hid)
    month = household_today(session, hid).replace(day=1)
    session.add(Budget(household_id=hid, month=month, amount=Decimal("1.00")))
    model = ScriptedModel.replying(
        '{"agent": "meals"}',
        tools(call("price_shopping_list")),
        '{"agent": "meals"}',
        tools(call("cart_confirm", cheaper=True)),
    )
    homeops = _homeops(model, session)

    priced = homeops.chat(THREAD, hid, "prepara la compra")  # 2,24 € against 1,00 €
    assert priced.cart_after is not None and priced.cart_after.drop == [1]
    assert "💡 Sin «Arroz redondo» (1,29 € menos) cabe" in priced.reply

    approved = homeops.chat(THREAD, hid, "apruébala sin esos")
    assert "cart_confirm(cheaper=true)" in model.seen[-1][0].text  # the model was told how
    assert approved.reply.startswith("✅ Compra aprobada: 0,95 €") and "⚠️" not in approved.reply
    saved = session.scalars(select(Cart).where(Cart.household_id == hid)).one()
    assert [line["name"] for line in saved.lines] == ["Leche entera"]
