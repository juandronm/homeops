"""Phase 0 exit check: the real local model returns a valid structured response."""

from typing import Literal

import pytest
from pydantic import BaseModel, Field

from homeops.llm.structured import structured_call

pytestmark = pytest.mark.llm


class ReceiptItem(BaseModel):
    name: str
    quantity: float = Field(gt=0)
    unit: Literal["g", "kg", "ml", "l", "unit"]


class ReceiptItems(BaseModel):
    items: list[ReceiptItem]


def test_local_model_returns_valid_structured_output() -> None:
    result = structured_call(
        "Extract the grocery items. Text: 'Compré 2 litros de leche semidesnatada, "
        "500 g de arroz y 6 huevos.'",
        ReceiptItems,
    )

    by_unit = {item.unit: item for item in result.items}
    assert len(result.items) == 3
    assert by_unit["l"].quantity == 2
    assert by_unit["g"].quantity == 500
    assert by_unit["unit"].quantity == 6
