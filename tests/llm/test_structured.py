from typing import Any, Literal

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field

from homeops.llm.structured import (
    StructuredOutputError,
    astructured_call,
    parse_output,
    response_format,
    structured_call,
)


class Item(BaseModel):
    name: str
    quantity: float = Field(gt=0)
    unit: Literal["g", "kg", "ml", "l", "unit"]


class RecordingFake(GenericFakeChatModel):
    """Fake model that remembers the messages and kwargs of every call."""

    calls: list[tuple[list[BaseMessage], dict[str, Any]]] = Field(default_factory=list)

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.calls.append((list(messages), kwargs))
        return super()._generate(messages, *args, **kwargs)


def fake(*replies: str) -> RecordingFake:
    return RecordingFake(messages=iter(AIMessage(r) for r in replies))


GOOD = '{"name": "leche", "quantity": 2, "unit": "l"}'


def test_valid_first_try_sends_json_schema() -> None:
    model = fake(GOOD)

    item = structured_call("2 litros de leche", Item, model=model)

    assert item == Item(name="leche", quantity=2, unit="l")
    assert len(model.calls) == 1
    sent = model.calls[0][1]["response_format"]
    assert sent["type"] == "json_schema"
    assert sent["json_schema"]["schema"]["title"] == "Item"


def test_retry_feeds_error_back_then_succeeds() -> None:
    model = fake('{"name": "leche", "quantity": -1, "unit": "litros"}', GOOD)

    item = structured_call("2 litros de leche", Item, model=model)

    assert item.quantity == 2
    second_prompt = model.calls[1][0]
    assert isinstance(second_prompt[-1], HumanMessage)
    feedback = str(second_prompt[-1].content)
    assert "quantity" in feedback
    assert "unit" in feedback


def test_gives_up_after_max_retries() -> None:
    model = fake("not json", "still not", "nope")

    with pytest.raises(StructuredOutputError) as info:
        structured_call("x", Item, model=model, max_retries=2)

    assert len(info.value.attempts) == 3
    assert info.value.attempts[0].raw == "not json"
    assert len(model.calls) == 3


def test_caller_messages_are_not_mutated() -> None:
    messages: list[BaseMessage] = [HumanMessage("2 litros de leche")]

    structured_call(messages, Item, model=fake("bad", GOOD))

    assert len(messages) == 1


def test_parse_strips_think_block_and_fences() -> None:
    text = '<think>\nhmm\n</think>\n```json\n{"name": "arroz", "quantity": 500, "unit": "g"}\n```'

    assert parse_output(text, Item).unit == "g"


def test_response_format_names_schema() -> None:
    assert response_format(Item)["json_schema"]["name"] == "Item"


async def _async_call() -> Item:
    return await astructured_call("x", Item, model=fake("{}", GOOD))


def test_async_version_retries() -> None:
    import asyncio

    assert asyncio.run(_async_call()).name == "leche"
