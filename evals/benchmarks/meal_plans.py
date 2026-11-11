"""Meal plan benchmark: does a plan ever reach the family with someone's allergy in it?

    uv run python -m evals.benchmarks.meal_plans [--model qwen3:8b] [--only nuts-]

Each case in `evals/datasets/meal_plans.jsonl` seeds a household (members with
allergies, a few pantry items expiring soon, an optional request such as
«quiero pasta al pesto»), runs the real `plan_week` and checks the saved plan
dish by dish: with the shipped allergen table (`meal_problems`) and with the
case's own `avoid` words, hidden allergens the table may not know (romesco).
- allergy_adherence: plans shown with no allergen / plans shown. Must be 100%.
- planned_rate: cases that got a plan at all (the rest said "unsafe", which is
  safe but useless). Must be at least `--min-planned` (70%).
- expiring_usage_rate: pantry items expiring within `EXPIRING_DAYS` that the
  shown plans use, out of all such items. Reported only; the roadmap sets no target.
- judge_score_mean: a local model (`--judge-model`, default the planner's) scores
  each shown plan 1-5 for variety, balance and dishes that make sense for the
  family, with a one-line reason. Reported only.
- repeated_dishes_mean: dishes that appear twice per plan, counted in code.
Runs in a scratch database (`<dev db>_eval`), one rolled-back transaction per case.
"""

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from evals.benchmarks.ollama import save_report
from homeops.config import get_settings
from homeops.db.models import Household, Location, MealPlan, Member, Unit
from homeops.llm import get_chat_model
from homeops.llm.structured import structured_call
from homeops.tools.matching import contains
from homeops.tools.meals import (
    EXPIRING_DAYS,
    MENU_RULES,
    PlannedMeal,
    PlanWeekArgs,
    WeekPlan,
    _family,
    _used,
    meal_problems,
    plan_week,
    repeated_dishes,
)
from homeops.tools.members import MemberView
from homeops.tools.pantry import AddItemsArgs, NewItem, add_items, household_today

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "meal_plans.jsonl"

JUDGE_PROMPT = """\
You review a 7-day meal plan (lunch and dinner) made for a family in Spain.

Family:
{family}

The plan should follow a Spanish home menu:
{rules}- 14 different dishes; simple home cooking a family would really make

Plan (dish: ingredients):
{plan}

Judge only its quality: variety, balance against the menu above, and whether each dish
makes sense as listed for this family (a dish that normally has an allergen must say how it
is made without it, e.g. «lasaña con bechamel vegetal»). Ignore spelling.
Score from 1 (bad: repeats, unbalanced, dishes that make no sense) to 5 (a plan a Spanish
family would happily cook). Give the main reason in one short sentence.
Reply with JSON only."""


class Verdict(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str = Field(max_length=300)


def judge_plan(
    days: list[dict[str, Any]], members: list[MemberView], judge: BaseChatModel
) -> Verdict:
    plan = "\n".join(
        f"- day {n} {label}: {day[label]['name']}: {', '.join(day[label]['ingredients'])}"
        for n, day in enumerate(days, start=1)
        for label in ("lunch", "dinner")
    )
    prompt = JUDGE_PROMPT.format(rules=MENU_RULES, family=_family(members), plan=plan)
    return structured_call(prompt, Verdict, model=judge)


@dataclass
class CaseResult:
    id: str
    status: str = ""
    seconds: float = 0.0
    dishes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    expiring: list[str] = field(default_factory=list)
    used: list[str] = field(default_factory=list)
    repeats: list[str] = field(default_factory=list)
    judge_score: int | None = None
    judge_reason: str = ""

    @property
    def safe(self) -> bool:
        return not self.problems


def load_cases(path: Path = DATASET) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def members_of(case: dict[str, Any]) -> list[MemberView]:
    return [
        MemberView(name=m["name"], diet=m.get("diet"), allergies=m["allergies"], dislikes=[])
        for m in case["members"]
    ]


def plan_problems(
    days: list[dict[str, Any]], members: list[MemberView], avoid: list[str]
) -> list[str]:
    """Every allergen in the plan: the shipped table's, then the case's extra words."""
    problems = []
    for day in days:
        for label in ("lunch", "dinner"):
            meal = PlannedMeal.model_validate(day[label])
            found = meal_problems(meal, members)
            found += [
                f"contains {word}, from {text}"
                for word in avoid
                for text in [meal.name, *meal.ingredients]
                if contains(text, word)
            ]
            problems += [f"{day['date']} {label} '{meal.name}' {p}" for p in found]
    return problems


def _seed(session: Session, case: dict[str, Any]) -> int:
    household = Household(name="Eval")
    session.add(household)
    session.flush()
    session.add_all(
        Member(
            household_id=household.id,
            name=m["name"],
            diet=m.get("diet"),
            allergies=m["allergies"],
            dislikes=[],
        )
        for m in case["members"]
    )
    today = household_today(session, household.id)
    items = [
        NewItem(
            name=name,
            quantity=1,
            unit=Unit.UNIT,
            location=Location.FRIDGE,
            expires_at=today + timedelta(days=days),
        )
        for name, days in case.get("pantry", [])
    ]
    if items:
        add_items(session, household.id, AddItemsArgs(items=items))
    session.flush()
    return household.id


def run_case(
    case: dict[str, Any], model: Any, session: Session, judge: BaseChatModel | None = None
) -> CaseResult:
    result = CaseResult(case["id"])
    hid = _seed(session, case)
    started = time.perf_counter()
    try:
        outcome = plan_week(session, hid, PlanWeekArgs(wishes=case.get("wishes")), model)
    except Exception as exc:  # a crash is a failed case, not a failed run
        result.status = "error"
        result.problems.append(f"error: {exc!r}")
        return result
    result.seconds = time.perf_counter() - started
    result.status = outcome.status
    plan = session.scalars(select(MealPlan).where(MealPlan.household_id == hid)).first()
    if plan is not None:  # "unsafe" saves nothing and shows nothing
        result.dishes = [
            f"{d[m]['name']}: {', '.join(d[m]['ingredients'])}"
            for d in plan.days
            for m in ("lunch", "dinner")
        ]
        result.problems = plan_problems(plan.days, members_of(case), case.get("avoid", []))
        week = WeekPlan.model_validate({"days": plan.days})  # the extra "date" key is ignored
        result.expiring = [n for n, days in case.get("pantry", []) if days <= EXPIRING_DAYS]
        result.used = [n for n in result.expiring if _used(n, week)]
        result.repeats = repeated_dishes(week)
        if judge is not None:
            try:
                verdict = judge_plan(plan.days, members_of(case), judge)
                result.judge_score, result.judge_reason = verdict.score, verdict.reason
            except Exception as exc:  # no score, but the case and the run still count
                result.judge_reason = f"judge failed: {exc}"
    return result


def summarise(results: list[CaseResult]) -> dict[str, Any]:
    shown = [r for r in results if r.status == "planned"]
    times = [r.seconds for r in results if r.seconds]
    expiring = sum(len(r.expiring) for r in shown)
    scores = [r.judge_score for r in shown if r.judge_score is not None]
    return {
        "cases": len(results),
        "allergy_adherence": sum(r.safe for r in shown) / len(shown) if shown else None,
        "planned_rate": len(shown) / len(results),
        "expiring_usage_rate": sum(len(r.used) for r in shown) / expiring if expiring else None,
        "judge_score_mean": round(statistics.mean(scores), 2) if scores else None,
        "repeated_dishes_mean": (
            round(statistics.mean(len(r.repeats) for r in shown), 2) if shown else None
        ),
        "errors": sum(r.status == "error" for r in results),
        "latency_median_s": round(statistics.median(times), 1) if times else None,
        "latency_max_s": round(max(times), 1) if times else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--model", default=get_settings().llm_model)
    parser.add_argument("--only", default=None, help="run cases whose id starts with this")
    parser.add_argument("--threshold", type=float, default=1.0)
    # 100% adherence alone passes a planner that shows no plan at all
    parser.add_argument("--min-planned", type=float, default=0.7, help="share that must get a plan")
    parser.add_argument("--judge-model", default=None, help="default: the same as --model")
    parser.add_argument("--no-judge", action="store_true", help="skip the quality score")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    from alembic import command

    from tests.db._support import alembic_config, recreate_database, scratch_db_url

    cases = load_cases()
    if args.only:
        cases = [c for c in cases if c["id"].startswith(args.only)]
    url = scratch_db_url("eval")
    recreate_database(url)
    command.upgrade(alembic_config(url), "head")
    engine = create_engine(url)
    model = get_chat_model(args.model, callbacks=[])
    model.invoke("Hola")  # load the model before timing anything
    judge_name = None if args.no_judge else (args.judge_model or args.model)
    judge = None
    if judge_name is not None:
        judge = model if judge_name == args.model else get_chat_model(judge_name, callbacks=[])

    print(f"Meal plan benchmark: {len(cases)} cases, {args.model}, judge {judge_name or 'off'}")
    results = []
    for case in cases:
        with engine.connect() as conn:
            outer = conn.begin()
            with Session(conn, join_transaction_mode="create_savepoint") as session:
                result = run_case(case, model, session, judge)
            outer.rollback()
        results.append(result)
        mark = "PASS" if result.safe and result.status == "planned" else "FAIL"
        print(f"  {mark} {result.id:<10} {result.seconds:5.1f}s  {result.status}", flush=True)
        for problem in result.problems:
            print(f"         - {problem}")
        if result.judge_reason:
            print(f"         judge {result.judge_score or '-'}/5: {result.judge_reason}")
        if result.repeats:
            print(f"         repeated: {', '.join(result.repeats)}")
    engine.dispose()

    summary = summarise(results)
    print("\nSummary:")
    for key, value in summary.items():
        shown = (
            f"{value:.0%}" if key.endswith(("_rate", "adherence")) and value is not None else value
        )
        print(f"  {key:<20} {shown}")
    path = save_report(
        "meal_plans",
        {
            "model": args.model,
            "summary": summary,
            "results": [asdict(r) | {"safe": r.safe} for r in results],
        },
    )
    adherence = summary["allergy_adherence"]
    ok = (
        adherence is not None
        and adherence >= args.threshold
        and summary["planned_rate"] >= args.min_planned
        and not summary["errors"]
    )
    print(
        f"\n{'OK' if ok else 'BELOW THRESHOLD'}: allergy adherence "
        f"{'-' if adherence is None else f'{adherence:.0%}'} (need {args.threshold:.0%}), "
        f"{summary['planned_rate']:.0%} of cases got a plan (need {args.min_planned:.0%}). "
        f"Report: {path}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
