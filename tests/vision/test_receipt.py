import base64
import io
from datetime import date
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from PIL import Image
from pydantic import Field

from homeops.db.models import Unit
from homeops.vision.receipt import (
    ParsedReceipt,
    ReceiptLine,
    clean_lines,
    line_doubtful,
    pantry_quantity,
    parse_receipt,
    parse_spanish_date,
    prepare_image,
    printed_pack_size,
    totals_match,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("LECHE ENT. 1L", (1, Unit.L)),
        ("4 LECHE SEMI. 1,5L", (1.5, Unit.L)),  # leading count is not the size
        ("CERVEZA LATA 33CL", (330, Unit.ML)),  # cl -> ml
        ("MACARRONES 500G", (500, Unit.G)),
        ("PATATA 3KG", (3, Unit.KG)),
        ("Cafe molido 250g", (250, Unit.G)),
        ("HUEVOS L 12U", (12, Unit.UNIT)),
        ("YOGUR NATURAL 4X125G", (4, Unit.UNIT)),  # multipack: count the items
        ("ATUN CLARO PACK 3", (3, Unit.UNIT)),
        ("ACEITE OLIVA 1 LITRO", (1, Unit.L)),
        ("QUESO RALLADO 200 GR", (200, Unit.G)),
        ("Manzana golden 1,010 kg x 1,99 EUR/kg", (1.01, Unit.KG)),
        ("PAN BARRA", None),
        ("2 PLATANO CANARIO", None),
    ],
)
def test_printed_pack_size(text: str, expected: tuple[float, Unit] | None) -> None:
    assert printed_pack_size(text) == expected


def _line(text: str, **kwargs: Any) -> ReceiptLine:
    return ReceiptLine(text=text, name=text.title(), is_food=True, **kwargs)


def test_pantry_quantity_uses_printed_size_weight_or_count() -> None:
    assert pantry_quantity(_line("CERVEZA LATA 33CL", count=6)) == (1980, Unit.ML)
    assert pantry_quantity(_line("TOMATE PERA", weighed=True, weight_kg=0.512)) == (
        0.512,
        Unit.KG,
    )
    assert pantry_quantity(_line("PAN BARRA", count=2)) == (2, Unit.UNIT)


def test_clean_lines_folds_count_and_weight_rows_into_their_product() -> None:
    # Lidl prints "6 x 1,75" and "0,512 kg x 2,19 EUR/kg" under the product
    lines = clean_lines(
        [
            _line("Galletas maria 800g", line_total=10.5),
            _line("6 x 1,75", line_total=10.5),
            _line("Tomate pera", line_total=1.12),
            _line("0,512 kg x 2,19 EUR/kg"),
            _line("Pan barra", line_total=0.65),
        ]
    )

    assert [ln.text for ln in lines] == ["Galletas maria 800g", "Tomate pera", "Pan barra"]
    biscuits, tomatoes, _ = lines
    assert (biscuits.count, biscuits.unit_price) == (6, 1.75)
    assert (tomatoes.weighed, tomatoes.weight_kg, tomatoes.unit_price) == (True, 0.512, 2.19)


def test_clean_lines_lets_prices_fix_counts_and_weights() -> None:
    [oil, tomato, salmon] = clean_lines(
        [
            # count misread as the price: 17.90 / 8.95 = 2 bottles
            _line("ACEITE OLIVA V.E. 1L", count=17.9, unit_price=8.95, line_total=17.9),
            # "1,085" read as 1085 kg: 2.38 / 2.19 = 1.087 kg
            _line("TOMATE PERA", weighed=True, weight_kg=1085, unit_price=2.19, line_total=2.38),
            # weight missing, read as the count instead
            _line("SALMON FRESCO", weighed=True, count=0.278, unit_price=14.9, line_total=4.14),
        ]
    )

    assert oil.count == 2
    assert tomato.weight_kg == 1.087
    assert (salmon.count, salmon.weight_kg) == (1, 0.278)
    assert not any(line_doubtful(ln) for ln in (oil, tomato, salmon))


def test_line_doubtful_when_numbers_disagree_or_are_missing() -> None:
    assert line_doubtful(_line("TOMATE", weighed=True))  # no weight at all
    assert line_doubtful(_line("LECHUGA", weighed=True, weight_kg=4))  # 4 lettuces, not 4 kg
    assert line_doubtful(_line("PAN", count=1.5))  # half a loaf?
    assert line_doubtful(_line("PAN", count=2, unit_price=0.65, line_total=1.95))
    assert not line_doubtful(_line("PAN", count=3, unit_price=0.65, line_total=1.95))
    assert not line_doubtful(_line("PAN"))  # nothing to check against


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("15.10.26  15:10   0512 03 0770", date(2026, 10, 15)),  # Lidl, 2-digit year
        ("19/10/2026 10:03  OP: 005193", date(2026, 10, 19)),
        ("FECHA: 03-10-2026   HORA: 19:35", date(2026, 10, 3)),
        ("31/02/2026", None),  # impossible date
        ("sin fecha", None),
    ],
)
def test_parse_spanish_date_is_day_first(text: str, expected: date | None) -> None:
    assert parse_spanish_date(text) == expected


@pytest.mark.parametrize(
    ("total", "expected"), [(3.0, True), (3.04, True), (3.5, False), (None, None)]
)
def test_totals_match(total: float | None, expected: bool | None) -> None:
    receipt = ParsedReceipt(
        lines=[_line("PAN", line_total=1.3), _line("LECHE", line_total=1.7)], total=total
    )
    assert totals_match(receipt) is expected


def _png(width: int, height: int, mode: str = "RGBA") -> bytes:
    out = io.BytesIO()
    Image.new(mode, (width, height), "white").save(out, format="PNG")
    return out.getvalue()


def test_prepare_image_shrinks_and_converts_to_jpeg() -> None:
    with Image.open(io.BytesIO(prepare_image(_png(1000, 4000), max_side=1600))) as img:
        assert (img.format, img.mode, img.size) == ("JPEG", "RGB", (400, 1600))
    with Image.open(io.BytesIO(prepare_image(_png(300, 500)))) as img:
        assert img.size == (300, 500)  # small images are not enlarged


class RecordingFake(GenericFakeChatModel):
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.calls.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def test_parse_receipt_sends_image_and_checks_totals() -> None:
    reply = (
        '{"store": "Mercadona", "date_text": "19/10/2026 10:03", "total": 3.08, "lines": ['
        '{"text": "2 PAN BARRA", "name": "Pan", "count": 2, "line_total": 1.30, "is_food": true},'
        '{"text": "1 LECHE ENT. 1L", "name": "Leche entera", "line_total": 0.89, "is_food": true}'
        "]}"
    )
    model = RecordingFake(messages=iter([AIMessage(reply)]))

    result = parse_receipt(_png(200, 400), model=model)

    assert result.source == "vision"
    assert result.receipt.purchase_date == date(2026, 10, 19)
    assert (result.lines_sum, result.totals_match) == (2.19, False)  # a line is missing
    [message] = model.calls[0]
    image_part = message.content[1]
    assert isinstance(image_part, dict)
    url = image_part["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(url.split(",", 1)[1])[:2] == b"\xff\xd8"  # JPEG magic


def test_clean_lines_trusts_the_shelf_life_table_for_food() -> None:
    bread = _line("PAN BARRA").model_copy(update={"is_food": False})  # model said non-food
    bag = ReceiptLine(text="BOLSA PLASTICO", name="Bolsa", is_food=False)

    assert [ln.is_food for ln in clean_lines([bread, bag])] == [True, False]
