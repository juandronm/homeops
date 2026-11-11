"""The supervisor graph with a scripted model: routing, meals and inventory subgraphs."""

from contextlib import AbstractContextManager
from decimal import Decimal
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.agents.finance import FinanceAgent
from homeops.agents.inventory import InventoryAgent
from homeops.agents.meals import MealsAgent
from homeops.db import Budget, MealPlan, Member
from homeops.graph import HomeOps
from tests.agents.test_inventory_agent import _receipt, _stock, hid, reuse
from tests.fake_llm import ScriptedModel, call, tools
from tests.tools.test_meal_checks import meal, week

__all__ = ["hid"]  # fixture

THREAD = "telegram:1"


def _no_db() -> AbstractContextManager[Session]:
    raise AssertionError("this test should not touch the database")


def _homeops(
    model: ScriptedModel, session: Session | None = None, saver: InMemorySaver | None = None
) -> HomeOps:
    sessions = reuse(session) if session is not None else _no_db
    return HomeOps(
        model,
        InventoryAgent(model, sessions),
        MealsAgent(model, sessions),
        FinanceAgent(model, sessions),
        checkpointer=saver or InMemorySaver(),
    )


def _router_prompt(model: ScriptedModel, n: int = 0) -> str:
    system = model.seen[n][0]
    assert isinstance(system, SystemMessage)
    return system.text


@pytest.mark.db
def test_meal_questions_go_to_the_meals_agent(session: Session, hid: int) -> None:
    # The meals agent answers twice: no tool ran, so it is asked once more
    model = ScriptedModel.replying('{"agent": "meals"}', "Pronto.", "Pronto podré planificar.")
    homeops = _homeops(model, session)

    turn = homeops.chat(THREAD, hid, "¿Qué hago hoy para cenar?")

    assert turn.reply == "Pronto podré planificar."
    assert "You route messages" in _router_prompt(model)
    assert "user: ¿Qué hago hoy para cenar?" in model.seen[0][1].text
    assert "meals assistant" in _router_prompt(model, 1)
    assert model.bound[-1] == [
        "get_member_profiles",
        "set_member_profile",
        "plan_week",
        "get_meal_plan",
        "get_shopping_list",
    ]
    assert homeops.graph.get_state(homeops._config(THREAD)).values["route"] == "meals"


@pytest.mark.db
def test_the_meals_agent_saves_a_profile(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(
        '{"agent": "meals"}',
        tools(call("set_member_profile", name="Ana", add_allergies=["frutos secos"])),
        "Apuntado: Ana es alérgica a los frutos secos.",
    )
    homeops = _homeops(model, session)

    turn = homeops.chat(THREAD, hid, "Ana es alérgica a los frutos secos")

    assert turn.reply == "Apuntado: Ana es alérgica a los frutos secos."
    ana = session.scalars(select(Member).where(Member.household_id == hid)).one()
    assert (ana.name, ana.allergies) == ("Ana", ["frutos secos"])


@pytest.mark.db
def test_the_meals_agent_knows_who_is_writing(session: Session, hid: int) -> None:
    """In a group «soy alérgico» needs the sender's name, which the bot passes as `speaker`."""
    turn = ('{"agent": "meals"}', "¿Cómo te llamas?", "¿Cómo te llamas?")  # no tool: asked twice
    model = ScriptedModel.replying(*turn, *turn)
    homeops = _homeops(model, session)

    homeops.chat(THREAD, hid, "soy alérgico al marisco", speaker="Luis")
    homeops.chat(THREAD, hid, "soy vegetariano")  # no name known

    assert "The user writing now is Luis" in _router_prompt(model, 1)
    assert "writing now" not in _router_prompt(model, 4)


@pytest.mark.db
def test_a_new_allergy_is_saved_before_the_plan_is_made(session: Session, hid: int) -> None:
    fish = week(meal("Pasta con atún", "pasta", "atún"))
    safe = week(meal("Arroz con pollo", "arroz", "pollo"))
    model = ScriptedModel.replying(
        '{"agent": "meals"}',
        # The model asks for the plan first; the allergy must still count
        tools(
            call("plan_week"), call("set_member_profile", name="Lucas", add_allergies=["pescado"])
        ),
        fish.model_dump_json(),  # sent back: Lucas is allergic to fish
        safe.model_dump_json(),
    )

    _homeops(model, session).chat(THREAD, hid, "Lucas no puede comer pescado, planifica la semana")

    saved = session.scalars(select(MealPlan).where(MealPlan.household_id == hid)).one()
    assert saved.days[0]["lunch"]["name"] == "Arroz con pollo"


@pytest.mark.db
def test_an_unreadable_route_falls_back_to_inventory(session: Session, hid: int) -> None:
    # Two unreadable routes, then the inventory agent answers (twice: no tool ran)
    model = ScriptedModel.replying("no sé", "tampoco", "¡Hola!", "¡Hola! ¿En qué te ayudo?")
    homeops = _homeops(model, session)

    turn = homeops.chat(THREAD, hid, "hola")

    assert turn.reply == "¡Hola! ¿En qué te ayudo?"
    assert "pantry assistant" in _router_prompt(model, 2)  # the inventory agent answered


@pytest.mark.db
def test_pantry_messages_run_the_inventory_agent(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(
        '{"agent": "inventory"}',
        tools(call("consume_item", name="yogur", quantity=2)),
        "Quedan 2 yogures.",
        '{"agent": "inventory"}',
        tools(call("list_pantry", name="yogur")),
        "Te quedan 2 yogures.",
    )
    homeops = _homeops(model, session)

    turn = homeops.chat(THREAD, hid, "Me he comido 2 yogures")

    assert turn.reply == "Quedan 2 yogures."
    assert _stock(session, hid)["Yogur natural"] == 2
    # The next message: the router is told who answered before, and sees the conversation
    homeops.chat(THREAD, hid, "¿cuántos quedan?")
    router = model.seen[3]
    assert "answered just before: inventory" in router[0].text
    assert router[1].text.splitlines() == [
        "user: Me he comido 2 yogures",
        "assistant: Quedan 2 yogures.",
        "user: ¿cuántos quedan?",
    ]


@pytest.mark.db
def test_a_pending_receipt_skips_the_router(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(
        tools(call("receipt_remove_line", number=2)), "Quitada la cerveza."
    )
    homeops = _homeops(model, session)
    homeops.set_pending(THREAD, _receipt(), note="He leído un ticket.")

    turn = homeops.chat(THREAD, hid, "quita la cerveza")

    assert turn.reply == "Quitada la cerveza."
    assert "A receipt is waiting" in _router_prompt(model)  # first call is the inventory agent
    assert turn.after is not None and [i.name for i in turn.after.draft.items] == ["Leche entera"]
    assert homeops.pending(THREAD) == turn.after


def test_threads_saved_by_the_inventory_agent_still_load() -> None:
    """Chats from before the supervisor (Phase 1) keep their pending receipt."""
    saver = InMemorySaver()
    old = InventoryAgent(ScriptedModel.replying(), _no_db, checkpointer=saver)
    old.set_pending(THREAD, _receipt(), note="He leído un ticket.")

    homeops = _homeops(ScriptedModel.replying(), saver=saver)

    pending = homeops.pending(THREAD)
    assert pending is not None and pending.key == "abc"
    homeops.set_pending(THREAD, None)
    assert homeops.pending(THREAD) is None
    messages = homeops.graph.get_state(homeops._config(THREAD)).values["messages"]
    assert [m.text for m in messages] == ["He leído un ticket."]
    assert not any(isinstance(m, HumanMessage) for m in messages)
    assert isinstance(messages[0], AIMessage)


@pytest.mark.db
def test_a_new_plan_is_the_reply(session: Session, hid: int) -> None:
    from tests.tools.test_meal_checks import meal, week

    plan = week(meal("Lentejas", "lentejas", "zanahoria"))
    model = ScriptedModel.replying(
        '{"agent": "meals"}', tools(call("plan_week")), plan.model_dump_json()
    )
    homeops = _homeops(model, session)

    turn = homeops.chat(THREAD, hid, "Planifica el menú de la semana")

    assert turn.reply.startswith("🥗 Menú del")
    assert "Comida: Lentejas" in turn.reply
    assert len(model.seen) == 3  # router, agent, the plan itself: no retelling


@pytest.mark.db
def test_budget_questions_go_to_the_finance_agent(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(
        '{"agent": "finance"}', tools(call("set_budget", amount=400)), "no debería hablar"
    )
    homeops = _homeops(model, session)

    turn = homeops.chat(THREAD, hid, "El presupuesto de este mes es 400 €")

    assert turn.reply.startswith("💶 ")  # written by code, not the model
    assert "de 400,00 €" in turn.reply
    assert model.bound[-1] == ["set_budget", "get_budget_status", "get_monthly_report"]
    assert session.scalars(select(Budget.amount).where(Budget.household_id == hid)).all() == [
        Decimal("400.00")
    ]


@pytest.mark.db
def test_a_budget_the_user_never_said_is_not_saved(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(
        '{"agent": "finance"}',
        tools(call("set_budget", amount=400)),  # invented: the user gave no amount
        "¿Cuánto quieres gastar al mes?",
    )

    turn = _homeops(model, session).chat(THREAD, hid, "Quiero ponerme un presupuesto")

    assert turn.reply == "¿Cuánto quieres gastar al mes?"
    assert session.scalars(select(Budget).where(Budget.household_id == hid)).all() == []


@pytest.mark.db
def test_a_category_budget_needs_the_category_in_the_users_words(
    session: Session, hid: int
) -> None:
    model = ScriptedModel.replying(
        '{"agent": "finance"}', tools(call("set_budget", amount=50, category="Lácteos y huevos"))
    )
    turn = _homeops(model, session).chat(THREAD, hid, "Pon 50 € para la leche y los yogures")
    assert turn.reply.startswith("✅ Lácteos y huevos en ")

    model = ScriptedModel.replying(
        '{"agent": "finance"}',
        tools(call("set_budget", amount=100, category="Despensa")),  # «limpieza» is no food
        "¿Para qué categoría?",
    )
    turn = _homeops(model, session).chat(THREAD + "-2", hid, "100 € para limpieza")
    assert turn.reply == "¿Para qué categoría?"

    # nothing else saved
    rows = session.execute(select(Budget.category, Budget.amount).where(Budget.household_id == hid))
    assert [tuple(row) for row in rows] == [("Lácteos y huevos", Decimal("50.00"))]


@pytest.mark.db
def test_the_monthly_report_in_chat_points_to_the_chart(session: Session, hid: int) -> None:
    model = ScriptedModel.replying('{"agent": "finance"}', tools(call("get_monthly_report")))

    turn = _homeops(model, session).chat(THREAD, hid, "Dame el informe del mes")

    assert turn.reply.startswith("📊 Informe de ")
    assert "/informe " in turn.reply


@pytest.mark.db
def test_a_category_budget_can_be_corrected_in_a_follow_up(session: Session, hid: int) -> None:
    carne = "Carne y pescado"
    model = ScriptedModel.replying(
        '{"agent": "finance"}',
        tools(call("set_budget", amount=50, category=carne)),
        '{"agent": "finance"}',
        tools(call("set_budget", amount=60, category=carne)),  # «mejor 60» names no category
    )
    homeops = _homeops(model, session)

    homeops.chat(THREAD, hid, "Pon 50 € para carne")
    turn = homeops.chat(THREAD, hid, "Mejor 60")

    assert turn.reply.startswith(f"✅ {carne} en ")
    rows = session.execute(select(Budget.category, Budget.amount).where(Budget.household_id == hid))
    assert [tuple(row) for row in rows] == [(carne, Decimal("60.00"))]  # no whole-month budget


def test_every_model_call_carries_the_agent_that_made_it() -> None:
    """Langfuse names each call after this tag, to chart latency and tokens per agent."""
    agents: list[str | None] = []

    class Spy(BaseCallbackHandler):
        def on_chat_model_start(self, *args: Any, metadata: Any = None, **kwargs: Any) -> None:
            agents.append((metadata or {}).get("agent"))

    model = ScriptedModel.replying('{"agent": "finance"}', "Vale.", "Vale, dime cuánto.")
    model.callbacks = [Spy()]

    _homeops(model).chat(THREAD, 1, "Quiero un presupuesto")

    assert agents[0] == "supervisor"
    assert agents[1:] and set(agents[1:]) == {"finance"}
