import pytest

from homeops.tools.matching import matches, normalise, same_name


def test_normalise_strips_case_accents_and_punctuation() -> None:
    assert normalise("  Atún en ACEITE, 3x80g ") == "atun en aceite 3x80g"


@pytest.mark.parametrize(
    ("query", "name"),
    [
        ("leche", "Leche entera"),
        ("leche entera", "Leche"),  # item saved with a shorter name
        ("yogures", "Yogur natural"),  # Spanish plural -es
        ("huevos", "Huevo"),  # plural -s
        ("tomatoes", "Tomato"),  # English plural -es
        ("atun", "Atún"),
        ("pollo", "Pechuga de pollo"),
        ("pechuga pollo", "Pechuga de pollo"),  # stopwords ignored
    ],
)
def test_matches(query: str, name: str) -> None:
    assert matches(query, name)


@pytest.mark.parametrize(
    ("query", "name"),
    [
        ("leche", "Lechuga"),
        ("pan", "Panceta"),
        ("arroz integral", "Leche"),
        ("de", "Leche de avena"),  # only stopwords: matches nothing
    ],
)
def test_does_not_match(query: str, name: str) -> None:
    assert not matches(query, name)


def test_same_name() -> None:
    assert same_name("Yogures naturales", "yogur natural")
    assert not same_name("Leche", "Leche de avena")
