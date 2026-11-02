from homeops.tools.allergens import allergen_words, same_allergy


def test_same_allergy_in_other_words() -> None:
    assert same_allergy("nueces", "frutos secos")
    assert same_allergy("intolerancia a la lactosa", "leche")
    assert same_allergy("gluten", "celiaquía")  # two names of one row, in no food list
    assert same_allergy("lactosa", "lácteos")
    assert same_allergy("atún", "pescado")  # named by the food
    assert same_allergy("gambas", "marisco")
    assert same_allergy("kiwi", "kiwis")  # not in the table: its own words
    assert not same_allergy("leche", "huevo")  # both in flan, still different allergies
    assert not same_allergy("kiwi", "fresa")


def test_allergen_words_keep_the_allergy_then_its_foods() -> None:
    words = allergen_words("nueces")
    assert words[0] == "nueces" and "pesto" in words and "almendra" in words
