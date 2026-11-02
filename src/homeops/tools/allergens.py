"""The EU allergens in Spanish: what people call each allergy, and the foods that contain it.

Matched word by word, plurals and accents ignored. Used by the meal checks
(«frutos secos» also catches nueces, pesto) and by member profiles («nueces»
and «frutos secos» are the same allergy). An allergy not listed here is
matched by its own words only.
"""

from homeops.tools.matching import matches, same_name

# (names people use for the allergy, foods that contain it)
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


def _rows(allergy: str) -> set[int]:
    """Rows of `ALLERGENS` whose names this allergy is ("celiaquía" -> the gluten row)."""
    return {i for i, (names, _) in enumerate(ALLERGENS) if any(matches(allergy, n) for n in names)}


def allergen_words(allergy: str) -> list[str]:
    """Words that, in a dish, mean it contains `allergy`."""
    return [allergy, *(food for i in sorted(_rows(allergy)) for food in ALLERGENS[i][1])]


def same_allergy(a: str, b: str) -> bool:
    """The same allergy, even in other words: two names of one row («gluten» / «celiaquía»),
    or one named by a food of the other («atún» / «pescado»)."""
    return (
        bool(_rows(a) & _rows(b))
        or any(same_name(w, b) for w in allergen_words(a))
        or any(same_name(w, a) for w in allergen_words(b))
    )
