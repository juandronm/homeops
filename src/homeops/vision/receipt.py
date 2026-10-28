"""Read a supermarket receipt photo into structured lines.

The vision model only transcribes what is printed (count, pack size, line
price). Code does the arithmetic ("6 x LECHE 1L" -> 6 l) and checks the
line prices add up to the printed total, which is the main signal that a
line was missed or misread.
"""

import base64
import io
import logging
import re
import time
from datetime import date
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from homeops.config import get_settings
from homeops.db.models import Unit
from homeops.llm.client import get_chat_model
from homeops.llm.structured import structured_call
from homeops.tools.expiry import default_table

logger = logging.getLogger("homeops.vision")

MAX_SIDE = 1600  # px; keeps a receipt photo around 2-3k image tokens
TOTAL_TOLERANCE = 0.05  # EUR, for rounding on weighed items


class ReceiptLine(BaseModel):
    text: str = Field(description="The product text exactly as printed")
    name: str = Field(
        description="Readable Spanish product name: expand abbreviations, drop the pack size"
    )
    count: float = Field(default=1, gt=0, description="Packs bought; 1 for weighed items")
    weighed: bool = Field(default=False, description="Sold by weight: a kg weight is printed")
    weight_kg: float | None = Field(default=None, gt=0, description="Weighed items: the weight")
    unit_price: float | None = Field(
        default=None, description="Price of ONE pack, or price per kg if weighed, when printed"
    )
    line_total: float | None = Field(default=None, description="Price paid for the line, EUR")
    is_food: bool = Field(description="Food or drink; false for bags, cleaning, toiletries")


class ParsedReceipt(BaseModel):
    store: str | None = None
    date_text: str | None = Field(default=None, description="Purchase date exactly as printed")
    lines: list[ReceiptLine]
    total: float | None = Field(default=None, description="TOTAL printed on the receipt, EUR")

    @property
    def purchase_date(self) -> date | None:
        return parse_spanish_date(self.date_text) if self.date_text else None


class ReceiptParse(BaseModel):
    receipt: ParsedReceipt
    source: Literal["vision", "ocr"]
    lines_sum: float
    totals_match: bool | None = Field(description="None when the total could not be read")
    seconds: float


PROMPT = """\
Read this Spanish supermarket receipt and return JSON.

List EVERY purchased product, top to bottom, including bags and non-food.
Skip the header, totals, taxes (IVA), payment and footer lines.
A row like "6 x 1,75" or "0,512 kg x 2,19 EUR/kg" under a product belongs to
that product: use it for count / weight / unit_price, never as its own line.
For each product:
- text: the product text exactly as printed, e.g. "LECHE ENT. 1L"
- name: readable Spanish name, abbreviations expanded, pack size removed,
  e.g. "LECHE ENT. 1L" -> "Leche entera", "PECH. POLLO FILETES" -> "Pechuga de pollo en filetes"
- count: packs bought, from a leading quantity ("2 PAN BARRA"), an "N x price" row
  or a quantity column. 1 if not shown, and 1 for weighed items.
- weighed: true when the line shows a weight in kg ("0,512 kg", "0,512kg"), with or
  without a price per kg, e.g. fruit, vegetables, meat and fish from the counter.
- weight_kg: weighed items only, the printed weight ("0,512 kg" -> 0.512).
- unit_price: the price of one pack ("6 x 1,75" -> 1.75), or the price per kg
  for weighed items. null if not printed.
- line_total: the price paid for the whole line (decimal comma -> dot).
- is_food: true for food and drink; false for bags, cleaning products, toiletries.
Also: store name, date_text (the purchase date exactly as printed) and the printed TOTAL.
"""


# ------------------------------------------------------------------- dates

_DATE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})\b")


def parse_spanish_date(text: str) -> date | None:
    """Day first, as Spanish tills print it: "15.10.26", "28/10/2026", "28-10-2026"."""
    if not (m := _DATE.search(text)):
        return None
    day, month, year = (int(g) for g in m.groups())
    try:
        return date(year + 2000 if year < 100 else year, month, day)
    except ValueError:
        return None


# ------------------------------------------------- pack sizes and quantities

_NUM = r"(\d+(?:[.,]\d+)?)"
_UNIT_WORD = r"(KG|KILOS?|GRS?|G|ML|CL|LITROS?|LT|L)"
_MULTIPACK = re.compile(rf"\b(\d+)\s*[xX]\s*{_NUM}\s*{_UNIT_WORD}\b", re.IGNORECASE)
_SIZE = re.compile(rf"(?<![\w,.]){_NUM}\s*{_UNIT_WORD}\b", re.IGNORECASE)
_UNITS = re.compile(r"(?<![\w,.])(\d+)\s*(?:U|UDS?|UNIDADES)\b|\bPACK\s*(\d+)\b", re.IGNORECASE)
_UNIT_OF = {
    "kg": Unit.KG, "kilo": Unit.KG, "kilos": Unit.KG,
    "g": Unit.G, "gr": Unit.G, "grs": Unit.G,
    "ml": Unit.ML,
    "l": Unit.L, "lt": Unit.L, "litro": Unit.L, "litros": Unit.L,
}  # fmt: skip
# Rows that only carry numbers for the product above them
_COUNT_ROW = re.compile(rf"\s*(\d+)\s*[xX]\s*{_NUM}\s*(?:€|EUR)?\s*", re.IGNORECASE)
_WEIGHT_ROW = re.compile(
    rf"\s*{_NUM}\s*KG\s*[xX]?\s*{_NUM}\s*(?:€|EUR)\s*/\s*KG(?:\s+{_NUM})?\s*", re.IGNORECASE
)


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def printed_pack_size(text: str) -> tuple[float, Unit] | None:
    """Pack size printed in a product text: "LECHE 1,5L" -> (1.5, l), "33CL" -> (330, ml).

    Multipacks count items: "YOGUR 4X125G" -> (4, unit), "PACK 3" -> (3, unit).
    """
    if m := _MULTIPACK.search(text):
        return float(m.group(1)), Unit.UNIT
    if m := _UNITS.search(text):
        return float(m.group(1) or m.group(2)), Unit.UNIT
    if m := _SIZE.search(text):
        size, unit = _number(m.group(1)), m.group(2).lower()
        if unit == "cl":
            return size * 10, Unit.ML
        return size, _UNIT_OF[unit]
    return None


def clean_lines(lines: list[ReceiptLine]) -> list[ReceiptLine]:
    """Fold stray "6 x 1,75" rows into their product, then make the numbers agree.

    Prices are what the model reads best, so they decide: count = line total /
    unit price, and weight = line total / price per kg.
    """
    merged: list[ReceiptLine] = []
    for line in lines:
        prev = merged[-1] if merged else None
        if prev is not None and (m := _COUNT_ROW.fullmatch(line.text)):
            merged[-1] = prev.model_copy(
                update={"count": float(m.group(1)), "unit_price": _number(m.group(2))}
            )
        elif prev is not None and (m := _WEIGHT_ROW.fullmatch(line.text)):
            merged[-1] = prev.model_copy(
                update={
                    "weighed": True,
                    "count": 1.0,
                    "weight_kg": _number(m.group(1)),
                    "unit_price": _number(m.group(2)),
                }
            )
        else:
            merged.append(line)
    return [_reconcile(line) for line in merged]


def _reconcile(line: ReceiptLine) -> ReceiptLine:
    update: dict[str, float | bool] = {}
    if not line.is_food and default_table().match(line.name) is not None:
        update["is_food"] = True  # the shelf-life table knows it: it is food
    total, price = line.line_total, line.unit_price
    if line.weighed:
        weight = line.weight_kg
        if weight is None and line.count != int(line.count):
            weight = line.count  # the weight was read as a count
            update |= {"weight_kg": weight, "count": 1.0}
        if total and price:
            implied = round(total / price, 3)
            if weight is None or abs(weight - implied) > 0.02 * implied + 0.005:
                update["weight_kg"] = implied
    elif total and price:
        packs = total / price
        if round(packs) >= 1 and abs(packs - round(packs)) <= 0.02:
            update["count"] = float(round(packs))
    return line.model_copy(update=update) if update else line


def line_doubtful(line: ReceiptLine) -> bool:
    """The line's own numbers disagree, or something needed is missing: ask the user."""
    total, price = line.line_total, line.unit_price
    if line.weighed:
        if line.weight_kg is None or line.weight_kg == int(line.weight_kg):
            return True  # scales print grams: "4,000 kg" is almost surely a count of 4
        return bool(total and price and abs(line.weight_kg * price - total) > 0.02)
    if line.count != int(line.count):
        return True
    return bool(total and price and abs(line.count * price - total) > 0.011)


def pantry_quantity(line: ReceiptLine) -> tuple[float, Unit]:
    """What goes in the pantry: the weight, or count x the size printed on the pack."""
    if line.weighed and line.weight_kg is not None:
        return line.weight_kg, Unit.KG
    size = printed_pack_size(line.text)
    if size is None:
        return line.count, Unit.UNIT
    return round(line.count * size[0], 3), size[1]


# ---------------------------------------------------------------- parsing


def prepare_image(data: bytes, max_side: int = MAX_SIDE) -> bytes:
    """Upright (EXIF), RGB, at most `max_side` px, as JPEG."""
    with Image.open(io.BytesIO(data)) as original:
        img = ImageOps.exif_transpose(original).convert("RGB")
    img.thumbnail((max_side, max_side))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=90)
    return out.getvalue()


def vision_model() -> BaseChatModel:
    # qwen2.5vl has no thinking mode, so send no `reasoning_effort` at all
    return get_chat_model(get_settings().vision_model, reasoning=True)


def lines_sum(receipt: ParsedReceipt) -> float:
    return round(sum(line.line_total or 0 for line in receipt.lines), 2)


def totals_match(receipt: ParsedReceipt) -> bool | None:
    if receipt.total is None:
        return None
    return abs(lines_sum(receipt) - receipt.total) <= TOTAL_TOLERANCE


def parse_receipt(image: bytes, *, model: BaseChatModel | None = None) -> ReceiptParse:
    """Photo bytes -> parsed receipt. Raises `StructuredOutputError` if unreadable."""
    started = time.perf_counter()
    encoded = base64.b64encode(prepare_image(image)).decode()
    message = HumanMessage(
        content=[
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
        ]
    )
    receipt = structured_call([message], ParsedReceipt, model=model or vision_model())
    receipt = receipt.model_copy(update={"lines": clean_lines(receipt.lines)})
    result = ReceiptParse(
        receipt=receipt,
        source="vision",
        lines_sum=lines_sum(receipt),
        totals_match=totals_match(receipt),
        seconds=round(time.perf_counter() - started, 2),
    )
    logger.info(
        "receipt parsed lines=%d total=%s sum=%s match=%s in %.1fs",
        len(receipt.lines),
        receipt.total,
        result.lines_sum,
        result.totals_match,
        result.seconds,
    )
    return result
