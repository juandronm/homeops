from datetime import timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db import Household, MealPlan, Member, Unit
from homeops.tools.meals import (
    GetMealPlanArgs,
    PlanWeekArgs,
    WeekPlan,
    get_meal_plan,
    get_shopping_list,
    plan_week,
)
from homeops.tools.members import SetMemberProfileArgs, set_member_profile
from homeops.tools.pantry import AddItemsArgs, NewItem, add_items, household_today
from tests.fake_llm import ScriptedModel
from tests.tools.test_meal_checks import meal, week

pytestmark = pytest.mark.db


@pytest.fixture
def hid(session: Session) -> int:
    household = Household(name="Casa")
    session.add(household)
    session.flush()
    session.add(Member(household_id=household.id, name="Ana", allergies=["frutos secos"]))
    today = household_today(session, household.id)
    add_items(
        session,
        household.id,
        AddItemsArgs(
            items=[
                NewItem(name="Leche entera", quantity=1, unit=Unit.L, expires_at=today),
                NewItem(
                    name="Pechuga de pollo",
                    quantity=500,
                    unit=Unit.G,
                    expires_at=today + timedelta(days=2),
                ),
                NewItem(name="Arroz", quantity=1, unit=Unit.KG),
            ]
        ),
    )
    return household.id


def _json(plan: WeekPlan) -> str:
    return plan.model_dump_json()


SAFE = week(meal("Arroz con pollo", "arroz", "pollo"), meal("Natillas", "leche", "huevo"))
UNSAFE = week(meal("Ensalada de nueces", "lechuga", "nueces"))


def test_plan_is_saved_and_shows_what_it_uses(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(_json(SAFE))

    result = plan_week(session, hid, PlanWeekArgs(wishes="cenas ligeras"), model)

    assert result.status == "planned"
    assert "Comida: Arroz con pollo" in result.text
    assert "♻️ Aprovecha lo que caduca pronto: Leche entera, Pechuga de pollo" in result.text
    prompt = model.seen[0][0].text
    assert "- Leche entera: expires in 0 days" in prompt
    assert "- Ana: allergic to: frutos secos" in prompt
    assert "The user asks: cenas ligeras" in prompt
    assert "Arroz" in prompt  # the rest of the pantry
    saved = session.scalars(select(MealPlan).where(MealPlan.household_id == hid)).one()
    assert len(saved.days) == 7 and saved.days[0]["lunch"]["name"] == "Arroz con pollo"


def test_an_allergy_sends_the_plan_back(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(_json(UNSAFE), _json(SAFE))

    result = plan_week(session, hid, PlanWeekArgs(), model)

    assert result.status == "planned"
    feedback = model.seen[1][-1].text
    assert (
        "day 1 lunch 'Ensalada de nueces' contains frutos secos, from Ensalada de nueces "
        "(Ana is allergic)" in feedback
    )


def test_a_plan_that_stays_unsafe_is_never_saved(session: Session, hid: int) -> None:
    model = ScriptedModel.replying(_json(UNSAFE), _json(UNSAFE), _json(UNSAFE))

    result = plan_week(session, hid, PlanWeekArgs(), model)

    assert result.status == "unsafe"
    assert "nueces" not in result.text
    assert session.scalars(select(MealPlan).where(MealPlan.household_id == hid)).first() is None


def test_repeats_are_sent_back_once(session: Session, hid: int) -> None:
    twice = week(meal("Lentejas"), meal("Lentejas"))
    model = ScriptedModel.replying(_json(twice), _json(twice))

    result = plan_week(session, hid, PlanWeekArgs(), model)

    assert result.status == "planned"  # the second answer is taken, repeats or not
    assert "appear more than once: Lentejas" in model.seen[1][-1].text
    assert len(model.seen) == 2


def test_get_meal_plan(session: Session, hid: int) -> None:
    assert get_meal_plan(session, hid) == {"status": "no_plan"}
    plan_week(session, hid, PlanWeekArgs(), ScriptedModel.replying(_json(SAFE)))

    found = get_meal_plan(session, hid)

    today = household_today(session, hid)
    first, second = found["days"][:2]
    assert first["date"] == today.isoformat()
    assert first["day"].startswith("hoy (") and second["day"].startswith("mañana (")
    assert first["lunch"]["name"] == "Arroz con pollo"

    tomorrow = get_meal_plan(session, hid, GetMealPlanArgs(day="mañana"))
    assert [d["date"] for d in tomorrow["days"]] == [second["date"]]
    weekday = second["day"].split("(")[1].rstrip(")")
    by_name = get_meal_plan(session, hid, GetMealPlanArgs.model_validate({"day": weekday}))
    assert by_name["days"] == tomorrow["days"]


def test_an_allergy_added_after_the_plan_is_flagged(session: Session, hid: int) -> None:
    pesto = week(meal("Arroz con pollo", "arroz", "pollo"), meal("Pasta con atún", "pasta", "atún"))
    plan_week(session, hid, PlanWeekArgs(), ScriptedModel.replying(_json(pesto)))
    assert "allergy_warnings" not in get_meal_plan(session, hid)

    set_member_profile(session, hid, SetMemberProfileArgs(name="Lucas", add_allergies=["pescado"]))

    warnings = get_meal_plan(session, hid)["allergy_warnings"]
    assert len(warnings) == 1
    assert "dinner 'Pasta con atún' contains pescado" in warnings[0]
    assert "Lucas is allergic" in warnings[0]
    assert "allergy_warnings" not in get_meal_plan(session, hid, GetMealPlanArgs(day="mañana"))


def test_shopping_list_follows_the_pantry(session: Session, hid: int) -> None:
    assert get_shopping_list(session, hid) == {"status": "no_plan"}
    plan = week(meal("Arroz con pollo", "arroz", "pollo", "pimiento"), meal("Tortilla", "huevos"))
    result = plan_week(session, hid, PlanWeekArgs(), ScriptedModel.replying(_json(plan)))
    assert "🛒 Para comprar (4): calabacín, huevos, patata, pimiento" in result.text

    add_items(
        session, hid, AddItemsArgs(items=[NewItem(name="huevos", quantity=6, unit=Unit.UNIT)])
    )

    assert get_shopping_list(session, hid) == {
        "status": "found",
        "to_buy": ["calabacín", "patata", "pimiento"],
    }
