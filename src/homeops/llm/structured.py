"""Structured output: JSON-schema constrained call + Pydantic validation + retry.

Ollama turns `response_format={"type": "json_schema", ...}` into grammar-constrained
decoding, so the reply is almost always valid JSON. Pydantic then checks what the
grammar cannot (field rules, validators). On failure the error goes back to the
model as feedback and the call is retried.
"""

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ValidationError

from homeops.llm.client import get_chat_model

logger = logging.getLogger("homeops.llm")

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


@dataclass(frozen=True, slots=True)
class Attempt:
    raw: str
    error: str


class StructuredOutputError(Exception):
    """The model never produced output matching the schema."""

    def __init__(self, schema: type[BaseModel], attempts: list[Attempt]) -> None:
        self.schema = schema
        self.attempts = attempts
        last = attempts[-1].error if attempts else "no attempts"
        super().__init__(f"{schema.__name__}: no valid output after {len(attempts)} tries: {last}")


def response_format(schema: type[BaseModel]) -> dict[str, Any]:
    """OpenAI-style `response_format` for a Pydantic model."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "schema": schema.model_json_schema(),
            "strict": True,
        },
    }


def parse_output[T: BaseModel](text: str, schema: type[T]) -> T:
    """Strip think blocks / code fences, then validate. Raises ValidationError."""
    cleaned = _THINK.sub("", text).strip()
    fenced = _FENCE.match(cleaned)
    if fenced:
        cleaned = fenced.group(1)
    return schema.model_validate_json(cleaned)


def structured_call[T: BaseModel](
    messages: str | Sequence[BaseMessage],
    schema: type[T],
    *,
    model: BaseChatModel | None = None,
    max_retries: int = 2,
    config: RunnableConfig | None = None,
) -> T:
    """Ask `model` for a `schema` instance; retry up to `max_retries` times."""
    llm = model or get_chat_model()
    history = _as_messages(messages)
    attempts: list[Attempt] = []
    for _ in range(max_retries + 1):
        reply = llm.invoke(history, config=config, response_format=response_format(schema))
        result = _check(reply, schema, history, attempts)
        if result is not None:
            return result
    raise StructuredOutputError(schema, attempts)


async def astructured_call[T: BaseModel](
    messages: str | Sequence[BaseMessage],
    schema: type[T],
    *,
    model: BaseChatModel | None = None,
    max_retries: int = 2,
    config: RunnableConfig | None = None,
) -> T:
    """Async version of `structured_call`."""
    llm = model or get_chat_model()
    history = _as_messages(messages)
    attempts: list[Attempt] = []
    for _ in range(max_retries + 1):
        reply = await llm.ainvoke(history, config=config, response_format=response_format(schema))
        result = _check(reply, schema, history, attempts)
        if result is not None:
            return result
    raise StructuredOutputError(schema, attempts)


def _as_messages(messages: str | Sequence[BaseMessage]) -> list[BaseMessage]:
    return [HumanMessage(messages)] if isinstance(messages, str) else list(messages)


def _check[T: BaseModel](
    reply: BaseMessage,
    schema: type[T],
    history: list[BaseMessage],
    attempts: list[Attempt],
) -> T | None:
    """Validate one reply. On failure record it and add feedback to `history`."""
    raw = str(reply.text)
    try:
        return parse_output(raw, schema)
    except ValidationError as exc:
        error = _describe(exc)
    attempts.append(Attempt(raw=raw, error=error))
    logger.warning(
        "structured output invalid schema=%s try=%d: %s", schema.__name__, len(attempts), error
    )
    history.extend(
        [
            AIMessage(raw),
            HumanMessage(
                f"That reply is not valid for the {schema.__name__} schema: {error}. "
                "Reply again with only the corrected JSON."
            ),
        ]
    )
    return None


def _describe(exc: ValidationError) -> str:
    """Short, model-friendly list of what was wrong."""
    problems = [
        f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
        for err in exc.errors(include_url=False)
    ]
    return json.dumps(problems[:5], ensure_ascii=False)
