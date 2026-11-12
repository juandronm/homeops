"""Estimate when a product expires and where it should be stored.

The curated table (`homeops/data/shelf_life.csv`) always gives the numbers.
For products it does not know, an optional classifier (the LLM) only picks
one of the table's categories, so it can never invent a shelf life.
"""

import csv
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, create_model

from homeops.db.models import Location
from homeops.llm.structured import structured_call
from homeops.llm.untrusted import DATA_RULE, clean, data_block
from homeops.tools.matching import contains, word_count

logger = logging.getLogger("homeops.tools")

# Product name -> table category, or None when it cannot tell
Classifier = Callable[[str], str | None]


@dataclass(frozen=True, slots=True)
class ShelfLife:
    category: str
    keywords: tuple[str, ...]
    default_location: Location
    days: Mapping[Location, int]  # only the places the product can be kept


class ShelfLifeTable:
    def __init__(self, entries: Iterable[ShelfLife]) -> None:
        self.entries = list(entries)
        self._by_category = {e.category: e for e in self.entries}

    @classmethod
    def load(cls, path: Path | None = None) -> "ShelfLifeTable":
        source = path or files("homeops.data").joinpath("shelf_life.csv")
        lines = source.read_text(encoding="utf-8").splitlines()
        rows = csv.DictReader(line for line in lines if not line.startswith("#"))
        return cls(_parse_row(row) for row in rows)

    @property
    def categories(self) -> list[str]:
        return [e.category for e in self.entries]

    def get(self, category: str) -> ShelfLife | None:
        return self._by_category.get(category)

    def match(self, name: str) -> ShelfLife | None:
        """Most specific keyword match; ties go to the earlier row."""
        best: tuple[int, ShelfLife] | None = None
        for entry in self.entries:
            score = max((word_count(k) for k in entry.keywords if contains(name, k)), default=0)
            if score and (best is None or score > best[0]):
                best = (score, entry)
        return best[1] if best else None


def _parse_row(row: dict[str, str]) -> ShelfLife:
    days = {
        location: int(row[f"{location.value}_days"])
        for location in Location
        if row[f"{location.value}_days"].strip()
    }
    default = Location(row["default_location"])
    if default not in days:
        raise ValueError(f"{row['category']}: no days for default location {default.value}")
    return ShelfLife(
        category=row["category"],
        keywords=tuple(k.strip() for k in row["keywords"].split("|") if k.strip()),
        default_location=default,
        days=days,
    )


@lru_cache
def default_table() -> ShelfLifeTable:
    return ShelfLifeTable.load()


# ---------------------------------------------------------------------- tool


class EstimateExpiryArgs(BaseModel):
    """Estimate how long an unopened product keeps and where to store it."""

    name: str = Field(min_length=1, description="Product name")
    location: Location | None = Field(
        default=None, description="Where it will be kept; omit to get the usual place"
    )


class ExpiryEstimate(BaseModel):
    category: str | None
    location: Location
    shelf_life_days: int | None = Field(description="None: unknown, or not kept in this place")
    expires_at: date | None
    source: Literal["table", "llm", "none"]


def estimate_expiry(
    args: EstimateExpiryArgs,
    today: date,
    *,
    table: ShelfLifeTable | None = None,
    classify: Classifier | None = None,
) -> ExpiryEstimate:
    table = table or default_table()
    entry, source = table.match(args.name), "table"
    if entry is None and classify is not None:
        category = classify(args.name)
        entry, source = (table.get(category) if category else None), "llm"
    if entry is None:
        return ExpiryEstimate(
            category=None,
            location=args.location or Location.PANTRY,
            shelf_life_days=None,
            expires_at=None,
            source="none",
        )

    location = args.location or entry.default_location
    days = entry.days.get(location)
    return ExpiryEstimate(
        category=entry.category,
        location=location,
        shelf_life_days=days,
        expires_at=today + timedelta(days=days) if days is not None else None,
        source="table" if source == "table" else "llm",
    )


# ----------------------------------------------------------- LLM classifier

UNKNOWN = "unknown"


def llm_classifier(
    table: ShelfLifeTable | None = None, model: BaseChatModel | None = None
) -> Classifier:
    """Classifier backed by the local LLM, constrained to the table's categories.

    Errors (model down, invalid output) return None: an estimate is optional,
    so adding items must never fail because of it. Answers are cached.
    """
    table = table or default_table()
    choices: Any = Literal[(*table.categories, UNKNOWN)]
    schema = create_model(
        "ProductCategory",
        category=(choices, Field(description="Best matching category, or unknown")),
    )
    guide = "\n".join(f"- {e.category}: {', '.join(e.keywords[:6])}" for e in table.entries)
    prompt = (
        "Classify a grocery product from a Spanish supermarket into one of these "
        "food categories (examples after each). Answer '{unknown}' if it is not "
        "food or drink, or fits none.\n\n{guide}\n\nProduct: {name}\n{rule}"
    )

    @lru_cache(maxsize=1024)
    def classify(name: str) -> str | None:
        try:
            result = structured_call(
                prompt.format(
                    unknown=UNKNOWN, guide=guide, name=data_block(clean(name)), rule=DATA_RULE
                ),
                schema,
                model=model,
            )
        except Exception:
            logger.warning("category classification failed for %r", name, exc_info=True)
            return None
        category: str = result.category  # type: ignore[attr-defined]
        return None if category == UNKNOWN else category

    return classify
