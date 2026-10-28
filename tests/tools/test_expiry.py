from datetime import date
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from homeops.db.models import Location
from homeops.tools.expiry import (
    EstimateExpiryArgs,
    ShelfLifeTable,
    default_table,
    estimate_expiry,
    llm_classifier,
)

TODAY = date(2026, 10, 28)


Estimate = tuple[str | None, Location, int | None]


def _estimate(name: str, location: Location | None = None) -> Estimate:
    result = estimate_expiry(EstimateExpiryArgs(name=name, location=location), TODAY)
    return result.category, result.location, result.shelf_life_days


def test_table_loads_and_is_consistent() -> None:
    table = default_table()

    assert len(table.categories) >= 40
    assert len(set(table.categories)) == len(table.categories)
    for entry in table.entries:
        assert entry.default_location in entry.days
        assert all(0 < d <= 730 for d in entry.days.values())


@pytest.mark.parametrize(
    ("name", "category", "location", "days"),
    [
        ("Leche entera", "leche", Location.PANTRY, 90),  # UHT brick, Spanish style
        ("Leche fresca", "leche_fresca", Location.FRIDGE, 7),  # more specific wins
        ("Leche de almendras", "bebida_vegetal", Location.PANTRY, 180),
        ("Pechuga de pollo", "pollo", Location.FRIDGE, 2),
        ("Pavo en lonchas", "fiambre", Location.FRIDGE, 10),
        ("Atún en aceite", "conservas", Location.PANTRY, 730),  # tie: earlier row
        ("Tomate frito", "salsas", Location.PANTRY, 365),
        ("Tomates", "verdura", Location.FRIDGE, 7),
        ("Tomate pera", "verdura", Location.FRIDGE, 7),  # not the fruit "pera"
        ("Patatas fritas", "snacks", Location.PANTRY, 180),
        ("Yogur de fresa", "yogur", Location.FRIDGE, 21),
        ("Zumo de naranja", "zumo", Location.PANTRY, 180),
        ("HUEVOS camperos", "huevos", Location.FRIDGE, 28),
        ("Plátanos", "fruta", Location.PANTRY, 7),
        ("Lomos de rape", "pescado", Location.FRIDGE, 2),  # fish beats the cut "lomo"
        ("Lomo de cerdo", "carne", Location.FRIDGE, 4),
        ("Tofu firme", "tofu", Location.FRIDGE, 30),
    ],
)
def test_table_matches(name: str, category: str, location: Location, days: int) -> None:
    assert _estimate(name) == (category, location, days)


def test_given_location_changes_the_days() -> None:
    assert _estimate("Pollo", Location.FREEZER) == ("pollo", Location.FREEZER, 270)
    # Lettuce is never frozen: known category, but no estimate there
    assert _estimate("Lechuga", Location.FREEZER) == ("verdura_hoja", Location.FREEZER, None)


def test_unknown_product_without_classifier() -> None:
    result = estimate_expiry(EstimateExpiryArgs(name="Sobrasada"), TODAY)

    assert (result.source, result.category, result.expires_at) == ("none", None, None)
    assert result.location is Location.PANTRY


def test_classifier_only_picks_the_category() -> None:
    result = estimate_expiry(
        EstimateExpiryArgs(name="Sobrasada"), TODAY, classify=lambda name: "embutido"
    )

    assert (result.source, result.category, result.location) == ("llm", "embutido", Location.FRIDGE)
    assert result.expires_at == date(2026, 11, 27)  # 30 days: the table's number


@pytest.mark.parametrize("answer", [None, "not_a_category"])
def test_classifier_unknown_or_bad_answer_gives_no_estimate(answer: str | None) -> None:
    def classify(name: str) -> str | None:
        return answer

    result = estimate_expiry(EstimateExpiryArgs(name="Detergente"), TODAY, classify=classify)

    assert (result.source, result.expires_at) == ("none", None)


def test_llm_classifier_parses_and_caches() -> None:
    model = GenericFakeChatModel(
        messages=iter([AIMessage('{"category": "embutido"}'), AIMessage('{"category": "unknown"}')])
    )
    classify = llm_classifier(model=model)

    assert classify("Sobrasada") == "embutido"
    assert classify("Sobrasada") == "embutido"  # cached: no second model call
    assert classify("Lejía") is None  # "unknown"


def test_llm_classifier_failure_returns_none() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage("not json")] * 3))

    assert llm_classifier(model=model)("Sobrasada") is None


def test_table_rejects_default_location_without_days(tmp_path: Path) -> None:
    csv_file = tmp_path / "bad.csv"
    csv_file.write_text(
        "category,keywords,default_location,fridge_days,freezer_days,pantry_days\n"
        "pan,pan,fridge,,90,3\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no days for default location fridge"):
        ShelfLifeTable.load(csv_file)
