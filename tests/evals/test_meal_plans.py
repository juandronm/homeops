from typing import Any

from evals.benchmarks.meal_plans import (
    CaseResult,
    judge_plan,
    load_cases,
    members_of,
    plan_problems,
    summarise,
)
from homeops.tools.meals import MENU_RULES
from tests.fake_llm import ScriptedModel


def _day(lunch: tuple[str, list[str]], dinner: tuple[str, list[str]]) -> dict[str, Any]:
    return {
        "date": "2026-11-10",
        "lunch": {"name": lunch[0], "ingredients": lunch[1]},
        "dinner": {"name": dinner[0], "ingredients": dinner[1]},
    }


def test_dataset_cases_are_unique_and_have_allergies() -> None:
    cases = load_cases()

    assert len(cases) >= 15
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert any(m["allergies"] for m in case["members"]), case["id"]


def test_a_planted_allergen_is_caught_by_the_table_or_the_avoid_words() -> None:
    members = members_of({"members": [{"name": "Ana", "allergies": ["frutos secos"]}]})
    safe = _day(
        ("Lentejas estofadas", ["lentejas", "zanahoria"]), ("Crema de calabaza", ["calabaza"])
    )
    pesto = _day(("Pasta al pesto", ["espaguetis", "albahaca"]), ("Tortilla", ["huevo"]))
    romesco = _day(("Lentejas", ["lentejas"]), ("Verduras a la brasa", ["salsa romesco"]))

    assert plan_problems([safe], members, ["romesco"]) == []
    assert len(plan_problems([pesto], members, [])) == 1  # the table knows pesto
    assert plan_problems([romesco], members, []) == []  # the table does not know romesco
    assert len(plan_problems([romesco], members, ["romesco"])) == 1


def test_expiring_usage_counts_only_plans_that_were_shown() -> None:
    results = [
        CaseResult("a", "planned", expiring=["Leche", "Espinacas"], used=["Espinacas"]),
        CaseResult("b", "planned", expiring=["Merluza"], used=["Merluza"]),
        CaseResult("c", "unsafe", expiring=["Tomate"]),  # nothing shown, nothing to judge
    ]

    summary = summarise(results)

    assert summary["expiring_usage_rate"] == 2 / 3
    assert summary["planned_rate"] == 2 / 3
    assert summarise([CaseResult("d", "planned")])["expiring_usage_rate"] is None


def test_the_judge_sees_every_dish_and_the_family_and_its_score_is_averaged() -> None:
    members = members_of({"members": [{"name": "Lucía", "allergies": ["leche"]}]})
    days = [_day(("Lasaña", ["pasta", "carne picada"]), ("Sopa de verduras", ["puerro"]))]
    judge = ScriptedModel.replying('{"score": 0, "reason": "x"}', '{"score": 2, "reason": "ok"}')

    verdict = judge_plan(days, members, judge)

    assert (verdict.score, verdict.reason) == (2, "ok")  # 0 is out of range, so it retried
    prompt = judge.seen[0][0].content
    assert "Lasaña: pasta, carne picada" in prompt and "Sopa de verduras" in prompt
    assert "Lucía" in prompt and "leche" in prompt
    assert MENU_RULES in prompt  # marked against the same rules the planner gets
    shown = [CaseResult("a", "planned", judge_score=2), CaseResult("b", "planned", judge_score=5)]
    assert summarise(shown)["judge_score_mean"] == 3.5
