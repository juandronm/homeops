"""LangChain callback that logs latency and token usage for every chat model call."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

logger = logging.getLogger("homeops.llm")


@dataclass(frozen=True, slots=True)
class LLMCallStats:
    model: str
    latency_s: float
    input_tokens: int | None
    output_tokens: int | None

    @property
    def tokens_per_second(self) -> float | None:
        """Output tokens over wall time (includes prompt processing)."""
        if self.output_tokens is None or self.latency_s <= 0:
            return None
        return self.output_tokens / self.latency_s


class UsageLoggingHandler(BaseCallbackHandler):
    """Logs one line per call; optionally hands the stats to `on_stats`."""

    def __init__(self, on_stats: Callable[[LLMCallStats], None] | None = None) -> None:
        self._on_stats = on_stats
        self._started: dict[UUID, tuple[float, str]] = {}

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        params = kwargs.get("invocation_params") or {}
        model = (metadata or {}).get("ls_model_name") or params.get("model") or "unknown"
        self._started[run_id] = (time.perf_counter(), str(model))

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        start = self._started.pop(run_id, None)
        if start is None:
            return
        started_at, model = start
        input_tokens, output_tokens = _usage(response)
        stats = LLMCallStats(
            model=model,
            latency_s=time.perf_counter() - started_at,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        tps = stats.tokens_per_second
        logger.info(
            "llm call model=%s latency=%.2fs in=%s out=%s tok/s=%s",
            stats.model,
            stats.latency_s,
            stats.input_tokens,
            stats.output_tokens,
            f"{tps:.1f}" if tps is not None else "n/a",
        )
        if self._on_stats is not None:
            self._on_stats(stats)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        start = self._started.pop(run_id, None)
        if start is None:
            return
        started_at, model = start
        logger.warning(
            "llm call failed model=%s latency=%.2fs error=%s: %s",
            model,
            time.perf_counter() - started_at,
            type(error).__name__,
            error,
        )


def _usage(response: LLMResult) -> tuple[int | None, int | None]:
    """Token counts from the message usage metadata, else from llm_output."""
    for generations in response.generations:
        for gen in generations:
            if isinstance(gen, ChatGeneration) and isinstance(gen.message, AIMessage):
                usage = gen.message.usage_metadata
                if usage:
                    return usage["input_tokens"], usage["output_tokens"]
    token_usage = (response.llm_output or {}).get("token_usage") or {}
    return token_usage.get("prompt_tokens"), token_usage.get("completion_tokens")
