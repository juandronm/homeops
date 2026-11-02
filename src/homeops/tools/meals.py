"""Meal plan tools: plan the week, show the saved plan, list what to buy.

The model drafts the dishes; code decides whether the plan is safe. Every
dish is checked against every member's allergies with a keyword table (the
EU allergens, in Spanish), so "frutos secos" also catches "nueces" or
"pesto". The model's own opinion is not asked: it flags plain chicken as
egg. A plan that still breaks an allergy after the retries is never
saved or shown.
"""

import logging
from datetime import date, timedelta
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db.models import MealPlan
from homeops.llm.structured import structured_call
from homeops.tools.matching import contains, matches, normalise, same_name
from homeops.tools.members import MemberView, get_member_profiles
from homeops.tools.pantry import ListPantryArgs, household_today, list_pantry

logger = logging.getLogger(__name__)

DAYS = 7
EXPIRING_DAYS = 7  # items expiring within this many days should be used first
# Never worth a line on the shopping list
STAPLES = ("agua", "sal")
WEEKDAYS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

# ----------------------------------------------------------------- allergens
# (names people use for the allergy, foods that contain it). Matched word by
# word, plurals and accents ignored. An allergy not listed here is matched by
# its own words only.

ALLERGENS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (
        ("gluten", "celiaco", "celiaca", "celiaquia", "trigo"),
        ("trigo", "harina", "pan", "pasta", "espagueti", "macarron", "fideo", "cuscus",
         "cebada", "centeno", "avena", "seitan", "bizcocho", "galleta", "pizza", "lasana",
         "rebozado", "empanado", "empanada", "tostada", "croissant", "cerveza", "bulgur",
         "semola", "magdalena", "bechamel", "canelon", "croqueta", "picatoste", "crep"),
    ),
    (
        ("leche", "lactosa", "lacteos", "lacteo", "proteina de la leche"),
        ("leche", "queso", "yogur", "nata", "mantequilla", "requeson", "bechamel", "kefir",
         "helado", "mozzarella", "parmesano", "cuajada", "natillas", "flan", "batido"),
    ),
    (
        ("huevo",),
        ("huevo", "tortilla", "mayonesa", "merengue", "alioli", "revuelto", "flan",
         "natillas", "rebozado", "carbonara", "croqueta"),
    ),
    (
        ("frutos secos", "fruto seco", "nueces", "nuez", "almendra", "avellana"),
        ("nuez", "nueces", "almendra", "avellana", "anacardo", "pistacho", "pinon",
         "macadamia", "pecana", "pesto", "turron", "mazapan", "pralin", "frutos secos"),
    ),
    (("cacahuete", "mani"), ("cacahuete", "mani")),
    (
        ("marisco", "crustaceo", "molusco"),
        ("marisco", "gamba", "langostino", "cigala", "cangrejo", "bogavante", "langosta",
         "mejillon", "almeja", "berberecho", "calamar", "sepia", "pulpo", "chipiron", "navaja",
         "vieira", "ostra", "surimi", "carabinero"),
    ),
    (
        ("pescado",),
        ("pescado", "merluza", "bacalao", "salmon", "atun", "sardina", "boqueron", "anchoa",
         "dorada", "lubina", "rape", "caballa", "trucha", "emperador", "bonito", "rodaballo",
         "lenguado", "pescadilla", "gallo", "surimi"),
    ),
    (("soja",), ("soja", "tofu", "edamame", "tempeh", "miso")),
    (("sesamo",), ("sesamo", "tahini", "hummus")),
    (("apio",), ("apio",)),
    (("mostaza",), ("mostaza",)),
    (("altramuz",), ("altramuz",)),
    (("sulfito",), ("vino", "vinagre")),
]  # fmt: skip


def allergen_words(allergy: str) -> list[str]:
    """Words that, in a dish, mean it contains `allergy`."""
    words = [allergy]
    for names, foods in ALLERGENS:
        if any(matches(allergy, n) for n in names):
            words += foods
    return words


# ------------------------------------------------------------ model schemas


class PlannedMeal(BaseModel):
    name: str = Field(min_length=1, max_length=120, description="Dish name in Spanish")
    ingredients: list[str] = Field(
        min_length=1,
        max_length=15,
        description="Every ingredient in Spanish, generic names: 'pollo', 'arroz', 'tomate'",
    )


class PlannedDay(BaseModel):
    lunch: PlannedMeal
    dinner: PlannedMeal


class WeekPlan(BaseModel):
    days: list[PlannedDay] = Field(min_length=DAYS, max_length=DAYS)


# ------------------------------------------------------------- tool schemas


class PlanWeekArgs(BaseModel):
    """Make a new 7-day meal plan (lunch and dinner) for the family, using what expires soon."""

    wishes: str | None = Field(
        default=None,
        max_length=300,
        description="A special request the user made about the menu; empty if none",
    )


Day = Literal[
    "hoy", "mañana", "pasado mañana",
    "lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo",
]  # fmt: skip


class GetMealPlanArgs(BaseModel):
    """Show the saved meal plan: what to eat today, tomorrow or any day of the week."""

    day: Day | None = Field(
        default=None, description="The day the user asks about; empty for the whole plan"
    )


class GetShoppingListArgs(BaseModel):
    """What to buy for the rest of the saved meal plan: its ingredients not in the pantry."""


class PlanWeekResult(BaseModel):
    status: Literal["planned", "unsafe"]
    text: str = Field(description="The plan, ready to send to the user")
    problems: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------- checks


def meal_problems(meal: PlannedMeal, members: list[MemberView]) -> list[str]:
    """What in one dish someone is allergic to: "contains X, from Y (Ana is allergic)"."""
    texts = [meal.name, *meal.ingredients]
    problems = []
    for member in members:
        for allergy in member.allergies:
            words = allergen_words(allergy)
            culprit = next((t for t in texts for w in words if contains(t, w)), None)
            if culprit is not None:
                problems.append(f"contains {allergy}, from {culprit} ({member.name} is allergic)")
    return problems


def allergy_problems(plan: WeekPlan, members: list[MemberView]) -> list[str]:
    """Dishes that contain someone's allergy, as messages the model can act on."""
    return [
        f"day {n} {label} '{meal.name}' {problem}"
        for n, day in enumerate(plan.days, start=1)
        for label, meal in (("lunch", day.lunch), ("dinner", day.dinner))
        for problem in meal_problems(meal, members)
    ]


def repeated_dishes(plan: WeekPlan) -> list[str]:
    seen: list[str] = []
    repeats: list[str] = []
    for day in plan.days:
        for meal in (day.lunch, day.dinner):
            if any(same_name(meal.name, s) for s in seen):
                if not any(same_name(meal.name, r) for r in repeats):
                    repeats.append(meal.name)
            else:
                seen.append(meal.name)
    return repeats


def shopping_list(days: list[dict[str, Any]], pantry: list[str]) -> list[str]:
    """Ingredients of `days` with nothing like them in the pantry, alphabetical.

    shortcut: names only, no amounts (the plan has none); a pantry item with the
    same name counts as enough. Add amounts when the plan gets quantities.
    """
    wanted: list[str] = []
    for day in days:
        for meal in (day["lunch"], day["dinner"]):
            for ingredient in meal["ingredients"]:
                if not any(same_name(ingredient, w) for w in [*wanted, *STAPLES]):
                    wanted.append(ingredient)
    missing = [w for w in wanted if not any(matches(w, name) for name in pantry)]
    return sorted(missing, key=normalise)


def _used(name: str, plan: WeekPlan) -> bool:
    return any(
        matches(name, ingredient)
        for day in plan.days
        for meal in (day.lunch, day.dinner)
        for ingredient in meal.ingredients
    )


# ------------------------------------------------------------------- prompt

PROMPT = """\
Plan lunch (comida) and dinner (cena) for the next 7 days for a family in Spain.
Day 1 is today, {weekday} {today}.
Simple Spanish home cooking, 14 different dishes. Balance the week like a Spanish home menu:
- lunches: legumes twice, rice once, pasta once, meat twice, fish once
- dinners: lighter; vegetables or a cream soup, eggs, fish, chicken or turkey, salads;
  no main protein on two dinners in a row

Food that expires soon. Use each of these, on or before the day it expires:
{expiring}
Other food at home, to use where it fits:
{pantry}
Do not limit the menu to the food at home: add whatever a varied, balanced week needs
(fish, legumes, vegetables, fruit, pasta...). It goes on the shopping list.

Family:
{family}
Every meal must suit every member. Never use anything a member is allergic to,
including hidden ingredients (pesto has pine nuts, bechamel has milk and flour,
mayonnaise has egg). Avoid foods they dislike and respect their diets.
{wishes}
For each meal give the dish name and EVERY ingredient it needs in Spanish, whether at
home or not ("Espaguetis con tomate" -> espaguetis, tomate triturado, ajo, aceite de oliva).
Reply with JSON only."""


def _family(members: list[MemberView]) -> str:
    if not members:
        return "- (no profiles yet)"
    lines = []
    for m in members:
        parts = [f"diet: {m.diet}" if m.diet else None]
        parts.append(f"allergic to: {', '.join(m.allergies)}" if m.allergies else None)
        parts.append(f"dislikes: {', '.join(m.dislikes)}" if m.dislikes else None)
        if m.kcal:
            parts.append(f"{m.kcal} kcal/day")
        lines.append(f"- {m.name}: " + ("; ".join(p for p in parts if p) or "no restrictions"))
    return "\n".join(lines)


# -------------------------------------------------------------------- tools


def _days(start: date, plan: WeekPlan) -> list[dict[str, Any]]:
    return [
        {
            "date": (start + timedelta(days=n)).isoformat(),
            "lunch": day.lunch.model_dump(),
            "dinner": day.dinner.model_dump(),
        }
        for n, day in enumerate(plan.days)
    ]


def format_plan(
    days: list[dict[str, Any]], used: list[str], unused: list[str], to_buy: list[str]
) -> str:
    first, last = date.fromisoformat(days[0]["date"]), date.fromisoformat(days[-1]["date"])
    lines = [f"🥗 Menú del {first:%d/%m} al {last:%d/%m}"]
    for day in days:
        when = date.fromisoformat(day["date"])
        lines += [
            "",
            f"{WEEKDAYS[when.weekday()].capitalize()} {when:%d/%m}",
            f"  Comida: {day['lunch']['name']}",
            f"  Cena: {day['dinner']['name']}",
        ]
    if used:
        lines += ["", f"♻️ Aprovecha lo que caduca pronto: {', '.join(used)}"]
    if unused:
        lines += [f"⚠️ Caduca pronto y no está en el menú: {', '.join(unused)}"]
    if to_buy:
        lines += ["", f"🛒 Para comprar ({len(to_buy)}): {', '.join(to_buy)}"]
    return "\n".join(lines)


def plan_week(
    session: Session,
    household_id: int,
    args: PlanWeekArgs,
    model: BaseChatModel,
    *,
    retries: int = 2,
) -> PlanWeekResult:
    """Draft a plan, retry while it breaks an allergy, save it once it is safe."""
    today = household_today(session, household_id)
    members = get_member_profiles(session, household_id)
    items = list_pantry(session, household_id, ListPantryArgs())
    soon = [i for i in items if i.days_left is not None and i.days_left <= EXPIRING_DAYS]
    expiring = sorted(soon, key=lambda i: i.days_left or 0)  # soonest first
    others = sorted({i.name for i in items if i not in expiring})[:40]  # keeps the prompt short

    prompt = PROMPT.format(
        weekday=WEEKDAYS[today.weekday()],
        today=today.isoformat(),
        expiring="\n".join(
            f"- {i.name}: expires in {max(i.days_left or 0, 0)} days" for i in expiring
        )
        or "- (nothing)",
        pantry=", ".join(others) or "(nothing)",
        family=_family(members),
        wishes=f"The user asks: {args.wishes}\n" if args.wishes else "",
    )
    history: list[BaseMessage] = [HumanMessage(prompt)]
    problems: list[str] = []
    for attempt in range(retries + 1):
        plan = structured_call(history, WeekPlan, model=model, max_retries=1)
        problems = allergy_problems(plan, members)
        # Repeats are asked about once; allergies until the retries run out
        repeats = repeated_dishes(plan) if attempt == 0 else []
        logger.info("plan attempt %d: allergies %s, repeats %s", attempt, problems, repeats)
        if not problems and not repeats:
            break
        feedback = [f"it breaks allergies: {'; '.join(problems)}"] if problems else []
        if repeats:
            feedback.append(f"these dishes appear more than once: {', '.join(repeats)}")
        history += [
            AIMessage(plan.model_dump_json()),
            HumanMessage(
                f"Fix this plan: {'. And '.join(feedback)}. Replace those dishes with different "
                "ones and reply with the whole corrected plan as JSON."
            ),
        ]
    else:
        return PlanWeekResult(
            status="unsafe",
            text="No he conseguido un menú que respete todas las alergias. Prueba otra vez.",
            problems=problems,
        )

    days = _days(today, plan)
    session.add(MealPlan(household_id=household_id, week_start=today, days=days))
    session.flush()
    names = list(dict.fromkeys(i.name for i in expiring))
    used = [n for n in names if _used(n, plan)]
    unused = [n for n in names if n not in used]
    to_buy = shopping_list(days, [i.name for i in items])
    return PlanWeekResult(status="planned", text=format_plan(days, used, unused, to_buy))


def _latest(session: Session, household_id: int) -> MealPlan | None:
    return session.scalars(
        select(MealPlan).where(MealPlan.household_id == household_id).order_by(MealPlan.id.desc())
    ).first()


def get_shopping_list(session: Session, household_id: int) -> dict[str, Any]:
    """Recomputed each time, so what was bought since (and added to the pantry) drops off."""
    plan = _latest(session, household_id)
    if plan is None:
        return {"status": "no_plan"}
    today = household_today(session, household_id).isoformat()
    days = [d for d in plan.days if d["date"] >= today]  # ISO dates sort as text
    if not days:
        return {"status": "plan_over", "plan_ended": plan.days[-1]["date"]}
    pantry = [i.name for i in list_pantry(session, household_id, ListPantryArgs())]
    return {"status": "found", "to_buy": shopping_list(days, pantry)}


def get_meal_plan(
    session: Session, household_id: int, args: GetMealPlanArgs | None = None
) -> dict[str, Any]:
    """The latest saved plan, or one day of it; days labelled "hoy", "mañana", ...

    Checked again against today's allergies: one added after the plan was made
    comes back as `allergy_warnings` instead of being served.
    """
    plan = _latest(session, household_id)
    if plan is None:
        return {"status": "no_plan"}
    today = household_today(session, household_id)
    members = get_member_profiles(session, household_id)
    wanted = args.day if args else None
    days, warnings = [], []
    for d in plan.days:
        day = date.fromisoformat(d["date"])
        offset = (day - today).days
        if offset < 0:
            continue  # already eaten
        when = {0: "hoy", 1: "mañana", 2: "pasado mañana"}.get(offset)
        weekday = WEEKDAYS[day.weekday()]
        # A weekday means its next date: "el lunes" on a Monday is today
        if wanted is None or wanted in (when, weekday):
            label = f"{when} ({weekday})" if when else weekday
            days.append({"day": label, **d})
            for meal in ("lunch", "dinner"):
                dish = PlannedMeal.model_validate(d[meal])
                warnings += [
                    f"{label} {meal} '{dish.name}' {p}" for p in meal_problems(dish, members)
                ]
    if not days:
        return {"status": "not_in_plan", "plan_ends": plan.days[-1]["date"]}
    found: dict[str, Any] = {"status": "found", "days": days}
    if warnings:
        found["allergy_warnings"] = warnings
    return found
