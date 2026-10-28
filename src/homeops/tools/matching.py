"""Match the product names people type in chat to pantry item names.

Deliberately simple and deterministic: a household has at most a few hundred
items, so the matching runs in Python. Handles case, accents, Spanish and
English plurals ("yogures" ~ "yogur", "tomatoes" ~ "tomato") and partial
names ("pollo" ~ "pechuga de pollo").
"""

import re
import unicodedata

_STOPWORDS = frozenset({"de", "del", "la", "el", "los", "las", "con", "the", "of", "a"})


def normalise(text: str) -> str:
    """Lowercase, strip accents and punctuation: "Atún en aceite" -> "atun en aceite"."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", ascii_only.lower()))


def _words(text: str) -> list[str]:
    return [w for w in normalise(text).split() if w not in _STOPWORDS]


def _same_word(a: str, b: str) -> bool:
    if a == b:
        return True
    short, long = sorted((a, b), key=len)
    return long in (short + "s", short + "es")


def _contained(needles: list[str], haystack: list[str]) -> bool:
    return bool(needles) and all(any(_same_word(n, h) for h in haystack) for n in needles)


def matches(query: str, name: str) -> bool:
    """True when every word of one side appears in the other.

    Both directions, so "leche" finds "Leche entera" and "leche entera"
    still finds an item saved as just "Leche".
    """
    q, n = _words(query), _words(name)
    return _contained(q, n) or _contained(n, q)


def contains(name: str, phrase: str) -> bool:
    """One-way: every word of `phrase` is in `name` ("pechuga de pollo" contains "pollo")."""
    return _contained(_words(phrase), _words(name))


def word_count(text: str) -> int:
    """Meaningful words (stopwords skipped): how specific a keyword is."""
    return len(_words(text))


def same_name(a: str, b: str) -> bool:
    """Same product name, ignoring case, accents and plurals."""
    wa, wb = _words(a), _words(b)
    return len(wa) == len(wb) and all(_same_word(x, y) for x, y in zip(wa, wb, strict=True))
