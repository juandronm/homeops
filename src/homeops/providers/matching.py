"""Shopping-list item -> store product: the provider finds candidates, the model picks one.

    "leche semidesnatada" -> provider.search (closest in meaning) -> qwen3:8b picks
    -> Leche semidesnatada Hacendado, 6000 ml, 4,98 €

The model only answers with a candidate's number (schema-constrained), so it
can never invent a product or a price.
"""

import logging
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from pydantic import Field, create_model

from homeops.llm.structured import StructuredOutputError, structured_call
from homeops.llm.untrusted import DATA_RULE, clean, data_block
from homeops.providers.base import PriceProvider, StoreProduct
from homeops.tools.matching import contains
from homeops.vision.draft import UNIT_LABEL, format_amount, format_euros

logger = logging.getLogger(__name__)

PROMPT = """\
A family in Spain has «{item}» on its shopping list. Which of these {store} products is it?
{candidates}
{rule}
Pick the product a shopper means by those words. Prefer the plain, everyday version over
special ones (sin lactosa, ecológico, de codorniz, light...) and the raw ingredient over
prepared food (croquetas, empanado, rebozado, precocinado...) unless the list asks for them.
Among products that fit equally well, pick the cheapest per kg, l or unit.
Answer 0 if none of them is that product. Reply with JSON only."""


def describe(product: StoreProduct) -> str:
    """ "Leche semidesnatada Hacendado: 6000 ml, 4,98 € (0,83 €/l)" """
    size = f"{format_amount(float(product.unit_size))} {UNIT_LABEL[product.unit]}"
    unit_price = f"{format_euros(float(product.unit_price))} €/{UNIT_LABEL[product.price_unit]}"
    return f"{product.name}: {size}, {format_euros(float(product.price))} € ({unit_price})"


def best_match(
    provider: PriceProvider, item: str, *, model: BaseChatModel | None = None, k: int = 8
) -> StoreProduct | None:
    """The product `item` means in `provider`'s store, or None if nothing fits."""
    candidates = provider.search(item, limit=k)
    if not candidates:
        return None
    if len(candidates) == 1 and contains(candidates[0].name, item):
        # The only candidate, with every word of the item: qwen3:8b answers «none»
        # to exactly this case («Leche entera» for «leche entera»), so don't ask
        return candidates[0]
    numbers: Any = Literal[tuple(range(len(candidates) + 1))]
    schema = create_model(
        "ProductChoice",
        number=(numbers, Field(description="The chosen product's number, 0 if none fits")),
    )
    listed = "\n".join(f"{n}. {clean(describe(p))}" for n, p in enumerate(candidates, start=1))
    prompt = PROMPT.format(
        item=clean(item),
        store=provider.store.capitalize(),
        candidates=data_block(listed),
        rule=DATA_RULE,
    )
    try:
        choice: int = structured_call(prompt, schema, model=model).number  # type: ignore[attr-defined]
    except StructuredOutputError:
        logger.warning("no valid product choice for %r", item)
        return None
    return candidates[choice - 1] if choice else None
