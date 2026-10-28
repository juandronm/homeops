"""The real local model picks sensible shelf-life categories for unknown products."""

import pytest

from homeops.tools.expiry import default_table, llm_classifier

pytestmark = pytest.mark.llm


@pytest.mark.parametrize(
    ("name", "allowed"),
    [
        ("Sobrasada de Mallorca", {"embutido", "fiambre"}),
        ("Morcilla", {"embutido", "salchichas"}),  # black pudding
        ("Brie", {"queso", "queso_fresco"}),
        ("Kombucha", {"bebidas", "zumo"}),
        ("Lejía", {None}),  # bleach: not food
    ],
)
def test_classifies_products_missing_from_the_table(name: str, allowed: set[str | None]) -> None:
    assert default_table().match(name) is None  # really goes to the model
    assert llm_classifier()(name) in allowed
