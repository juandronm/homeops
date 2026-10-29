import pytest

from homeops.config import Settings


def test_defaults_target_rtx_4060_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("LLM_MODEL", "LLM_CONTEXT_TOKENS", "EMBED_DEVICE"):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)

    assert settings.llm_model == "qwen3:8b"
    assert settings.router_model == "qwen3:8b"
    assert settings.llm_context_tokens == 8192
    assert settings.embed_device == "cpu"
    assert settings.langfuse_enabled is False


def test_env_vars_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "qwen3:4b")
    monkeypatch.setenv("PRICE_PROVIDERS", '["mock", "mercadona"]')
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")

    settings = Settings(_env_file=None)

    assert settings.llm_model == "qwen3:4b"
    assert settings.price_providers == ["mock", "mercadona"]
    assert settings.langfuse_enabled is True


def test_empty_keys_mean_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")

    settings = Settings(_env_file=None)

    assert settings.langfuse_enabled is False
    assert settings.telegram_bot_token is None


def test_secrets_are_hidden_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:secret")

    settings = Settings(_env_file=None)

    assert "123:secret" not in repr(settings)


@pytest.mark.parametrize(("raw", "expected"), [("123", [123]), ("123, 456", [123, 456]), ("", [])])
def test_telegram_allowed_users_are_comma_separated(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: list[int]
) -> None:
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", raw)

    assert Settings(_env_file=None).telegram_allowed_users == expected
