from homeops.tools.meals import (
    PlannedDay,
    PlannedMeal,
    WeekPlan,
    allergy_problems,
    format_plan,
    repeated_dishes,
    shopping_list,
)
from homeops.tools.members import MemberView


def meal(name: str, *ingredients: str) -> PlannedMeal:
    return PlannedMeal(name=name, ingredients=list(ingredients) or [name])


def week(*meals: PlannedMeal) -> WeekPlan:
    """A 7-day plan: the given dishes first, then safe fillers."""
    filler = [meal(f"Crema de calabacín {n}", "calabacín", "patata") for n in range(14)]
    dishes = [*meals, *filler][:14]
    return WeekPlan(
        days=[PlannedDay(lunch=a, dinner=b) for a, b in zip(dishes[::2], dishes[1::2], strict=True)]
    )


ANA = MemberView(name="Ana", diet=None, allergies=["frutos secos"], dislikes=[])


def test_allergy_found_through_its_foods() -> None:
    plan = week(meal("Ensalada", "lechuga", "nueces"), meal("Pasta al pesto", "pasta", "pesto"))

    problems = allergy_problems(plan, [ANA])

    assert len(problems) == 2
    assert (
        problems[0] == "day 1 lunch 'Ensalada' contains frutos secos, from nueces (Ana is allergic)"
    )
    assert "day 1 dinner 'Pasta al pesto'" in problems[1]


def test_safe_plan_and_unknown_allergy() -> None:
    kiwi = MemberView(name="Lucas", diet=None, allergies=["kiwi"], dislikes=[])
    plan = week(meal("Macedonia", "plátano", "kiwis"))

    assert allergy_problems(week(), [ANA, kiwi]) == []
    assert len(allergy_problems(plan, [kiwi])) == 1  # matched by its own word, plural too


def test_common_allergens_reach_hidden_ingredients() -> None:
    members = [
        MemberView(name="Eva", diet=None, allergies=[a], dislikes=[])
        for a in ("gluten", "lactosa", "huevo", "marisco")
    ]
    plan = week(
        meal("Croquetas", "bechamel", "jamón"),  # gluten, milk, egg
        meal("Paella", "arroz", "gambas"),
    )

    assert len(allergy_problems(plan, members)) == 4


def test_format_plan() -> None:
    days = [
        {"date": f"2026-11-0{n}", "lunch": {"name": f"Comida {n}"}, "dinner": {"name": f"Cena {n}"}}
        for n in range(2, 9)
    ]

    text = format_plan(days, used=["Leche entera"], unused=["Yogur"], to_buy=["ajo", "pan"])

    assert text.splitlines()[:5] == [
        "🥗 Menú del 02/11 al 08/11",
        "",
        "Lunes 02/11",
        "  Comida: Comida 2",
        "  Cena: Cena 2",
    ]
    assert "♻️ Aprovecha lo que caduca pronto: Leche entera" in text
    assert "⚠️ Caduca pronto y no está en el menú: Yogur" in text
    assert text.endswith("🛒 Para comprar (2): ajo, pan")


def test_repeated_dishes() -> None:
    plan = week(meal("Pasta con tomate"), meal("Lentejas"), meal("pasta con tomates"))

    assert repeated_dishes(plan) == ["pasta con tomates"]
    assert repeated_dishes(week()) == []


def test_wishes_the_user_never_said_are_dropped() -> None:
    from homeops.agents.meals import ground

    said = "Planifica el menú, con cenas ligeras"
    assert ground("plan_week", {"wishes": "sin carne roja"}, said) == {}
    assert ground("plan_week", {"wishes": "cenas ligeras"}, said) == {"wishes": "cenas ligeras"}
    assert ground("plan_week", {"wishes": "cena ligera"}, said) == {"wishes": "cena ligera"}


def test_shopping_list_is_what_the_pantry_lacks() -> None:
    days = [
        {
            "date": "2026-11-02",
            "lunch": {"name": "x", "ingredients": ["Lentejas", "chorizo", "ajo", "sal", "agua"]},
            "dinner": {"name": "y", "ingredients": ["pechuga de pollo", "Ajo", "Espárragos"]},
        },
        {
            "date": "2026-11-03",
            "lunch": {"name": "z", "ingredients": ["lenteja", "arroz"]},
            "dinner": {"name": "w", "ingredients": ["aceite de oliva"]},
        },
    ]
    pantry = ["Lentejas pardinas", "Pollo", "Arroz"]

    # ingredients once each, staples left out, sorted ignoring accents and case
    assert shopping_list(days, pantry) == ["aceite de oliva", "ajo", "chorizo", "Espárragos"]
