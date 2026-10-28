"""Default callbacks for model calls: usage logging, plus Langfuse when configured."""

import logging
from functools import lru_cache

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

    public_key = settings.langfuse_public_key.get_secret_value()
    secret_key = settings.langfuse_secret_key.get_secret_value()
    _init_langfuse(public_key, secret_key, settings.langfuse_host)
    return CallbackHandler(public_key=public_key)


@lru_cache
def _init_langfuse(public_key: str, secret_key: str, host: str) -> None:
    """Create the Langfuse client once; handlers find it by public key."""
    from langfuse import Langfuse

    Langfuse(public_key=public_key, secret_key=secret_key, host=host)
