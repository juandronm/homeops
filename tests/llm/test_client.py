import logging
from collections.abc import Iterator

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from homeops.config import Settings
from homeops.llm import LLMCallStats, UsageLoggingHandler, get_callbacks, get_chat_model


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    for var in ("LLM_MODEL", "LLM_REASONING", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(var, raising=False)
    return Settings(_env_file=None)


def _fake_model(messages: Iterator[AIMessage]) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=messages)


def test_chat_model_uses_settings(settings: Settings) -> None:
    model = get_chat_model(settings=settings)

    assert model.model_name == "qwen3:8b"
    assert model.openai_api_base == "http://localhost:11434/v1"
    assert model.temperature == 0.0
    assert model.max_retries == 2
    assert model.reasoning_effort == "none"  # qwen3 thinking off by default


def test_reasoning_can_be_enabled_per_call(settings: Settings) -> None:
    model = get_chat_model(settings=settings, reasoning=True)

    assert model.reasoning_effort is None


def test_override_model_and_callbacks(settings: Settings) -> None:
    model = get_chat_model("qwen2.5vl:7b", settings=settings, callbacks=[])

    assert model.model_name == "qwen2.5vl:7b"
    assert model.callbacks == []


def test_default_callbacks_log_usage_without_langfuse(settings: Settings) -> None:
    callbacks = get_callbacks(settings)

    assert len(callbacks) == 1
    assert isinstance(callbacks[0], UsageLoggingHandler)


def test_langfuse_handler_added_when_keys_set(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langfuse")
    from langfuse.langchain import CallbackHandler

    from homeops.llm import tracing

    init_calls: list[tuple[str, str, str]] = []
    monkeypatch.setattr(tracing, "_init_langfuse", lambda *args: init_calls.append(args))
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    callbacks = get_callbacks(Settings(_env_file=None))

    assert init_calls == [("pk-test", "sk-test", "http://localhost:3000")]
    assert isinstance(callbacks[-1], CallbackHandler)


def test_usage_handler_logs_latency_and_tokens(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[LLMCallStats] = []
    handler = UsageLoggingHandler(on_stats=seen.append)
    reply = AIMessage(
        content="51",
        usage_metadata={"input_tokens": 24, "output_tokens": 3, "total_tokens": 27},
    )

    with caplog.at_level(logging.INFO, logger="homeops.llm"):
        _fake_model(iter([reply])).invoke("17*3?", config={"callbacks": [handler]})

    assert len(seen) == 1
    stats = seen[0]
    assert (stats.input_tokens, stats.output_tokens) == (24, 3)
    assert stats.latency_s >= 0
    assert "in=24 out=3" in caplog.text


def test_usage_handler_tolerates_missing_usage() -> None:
    seen: list[LLMCallStats] = []
    handler = UsageLoggingHandler(on_stats=seen.append)

    _fake_model(iter([AIMessage(content="ok")])).invoke("hi", config={"callbacks": [handler]})

    assert seen[0].output_tokens is None
    assert seen[0].tokens_per_second is None


def test_tokens_per_second() -> None:
    stats = LLMCallStats(model="m", latency_s=2.0, input_tokens=10, output_tokens=50)

    assert stats.tokens_per_second == 25.0
