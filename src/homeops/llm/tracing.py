"""Default callbacks for model calls: usage logging, plus Langfuse when configured."""

import logging
from functools import lru_cache
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from homeops.config import Settings, get_settings
from homeops.llm.callbacks import UsageLoggingHandler

logger = logging.getLogger("homeops.llm")


def get_callbacks(settings: Settings | None = None) -> list[BaseCallbackHandler]:
    settings = settings or get_settings()
    callbacks: list[BaseCallbackHandler] = [UsageLoggingHandler()]
    langfuse = _langfuse_handler(settings)
    if langfuse is not None:
        callbacks.append(langfuse)
    return callbacks


def _langfuse_handler(settings: Settings) -> BaseCallbackHandler | None:
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return None
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        logger.warning("Langfuse keys set but langfuse is not installed: uv sync --all-extras")
        return None

    class AgentNamedHandler(CallbackHandler):
        """Names each model call after its agent, so Langfuse charts can split by name."""

        def on_chat_model_start(self, *args: Any, **kwargs: Any) -> Any:
            return super().on_chat_model_start(*args, **named(kwargs))

        def on_llm_start(self, *args: Any, **kwargs: Any) -> Any:
            return super().on_llm_start(*args, **named(kwargs))

    public_key = settings.langfuse_public_key.get_secret_value()
    secret_key = settings.langfuse_secret_key.get_secret_value()
    _init_langfuse(public_key, secret_key, settings.langfuse_host)
    return AgentNamedHandler(public_key=public_key)


def named(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The call's `name` becomes the agent the supervisor graph tagged it with («meals»).

    Calls outside the graph (receipt photos, scheduled jobs) keep the model's own name.
    """
    agent = (kwargs.get("metadata") or {}).get("agent")
    return kwargs | {"name": agent} if agent else kwargs


@lru_cache
def _init_langfuse(public_key: str, secret_key: str, host: str) -> None:
    """Create the Langfuse client once; handlers find it by public key."""
    from langfuse import Langfuse

    Langfuse(public_key=public_key, secret_key=secret_key, host=host)
