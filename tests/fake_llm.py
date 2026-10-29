"""A scripted chat model for agent tests: replies in order, records what it saw."""

from collections.abc import Iterator, Sequence
from itertools import count
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from pydantic import Field

_ids = count(1)


def call(tool: str, /, **args: Any) -> dict[str, Any]:
    return {"name": tool, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}


def tools(*calls: dict[str, Any]) -> AIMessage:
    """A reply that only calls tools."""
    return AIMessage("", tool_calls=list(calls))


class ScriptedModel(GenericFakeChatModel):
    bound: list[list[str]] = Field(default_factory=list)  # tool names offered per call
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @classmethod
    def replying(cls, *replies: AIMessage | str) -> "ScriptedModel":
        messages: Iterator[AIMessage] = iter(
            r if isinstance(r, AIMessage) else AIMessage(r) for r in replies
        )
        return cls(messages=messages)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedModel":
        self.bound.append([t["function"]["name"] for t in tools])
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)
