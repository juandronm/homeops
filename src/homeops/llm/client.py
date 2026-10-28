"""Chat model factory for the local OpenAI-compatible server (Ollama)."""

from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

from homeops.config import Settings, get_settings
from homeops.llm.tracing import get_callbacks


def get_chat_model(
    model: str | None = None,
    *,
    temperature: float = 0.0,
    reasoning: bool | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
    settings: Settings | None = None,
    **kwargs: Any,
) -> ChatOpenAI:
    """Build a `ChatOpenAI` pointed at the local server.

    Defaults come from settings. `reasoning=None` uses `settings.llm_reasoning`.
    `callbacks=None` attaches usage logging (+ Langfuse if configured); pass `[]`
    for none. Extra kwargs go straight to `ChatOpenAI`.
    """
    settings = settings or get_settings()
    use_reasoning = settings.llm_reasoning if reasoning is None else reasoning

    params: dict[str, Any] = {
        "model": model or settings.llm_model,
        "base_url": settings.llm_base_url,
        "api_key": settings.llm_api_key,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": settings.llm_max_retries,
        "temperature": temperature,
        "stream_usage": True,
        "callbacks": get_callbacks(settings) if callbacks is None else callbacks,
    }
    if not use_reasoning:
        # Ollama maps "none" to think=false for thinking models like qwen3
        params["reasoning_effort"] = "none"
    params.update(kwargs)
    return ChatOpenAI(**params)
