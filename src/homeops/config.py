"""Application settings, loaded from environment variables and `.env`."""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local model server (Ollama, OpenAI-compatible API)
    # 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first and
    # adds ~2.3 s to every new connection (measured in Phase 0)
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: SecretStr = SecretStr("ollama")  # Ollama ignores it, the client needs one
    llm_model: str = "qwen3:8b"
    llm_context_tokens: int = Field(default=8192, gt=0)
    llm_timeout_seconds: float = Field(default=300.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)  # transport errors only
    # qwen3 "thinking" mode. Off by default: on the RTX 4060 it turns a 0.1 s
    # answer into ~8 s (hundreds of hidden tokens). Turn on per call if needed.
    llm_reasoning: bool = False
    vision_model: str = "qwen2.5vl:7b"
    embed_model: str = "bge-m3"
    embed_device: Literal["cpu", "cuda"] = "cpu"

    # Storage (127.0.0.1 for the same reason as above: via localhost, each new
    # Postgres connection waits for the IPv6 attempt to time out)
    database_url: str = "postgresql+psycopg://homeops:homeops@127.0.0.1:5432/homeops"

    # Observability (optional: tracing is enabled only when both keys are set)
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None

    # Chat interface (needed from Phase 1)
    telegram_bot_token: SecretStr | None = None
    # Telegram user ids allowed to use the bot, comma separated: "123,456".
    # Everyone listed shares one household. Empty means nobody can use it.
    telegram_allowed_users: Annotated[list[int], NoDecode] = []

    # Where carts get their prices: the real Mercadona catalogue, or the invented two-store
    # one in data/mock_prices.csv (fixed prices, for the demo household)
    price_provider: Literal["mercadona", "mock"] = "mercadona"

    # Try the scheduled jobs: all of them also run 10 s after the bot starts
    homeops_jobs_now: bool = False

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator(
        "langfuse_public_key", "langfuse_secret_key", "telegram_bot_token", mode="before"
    )
    @classmethod
    def _empty_secret_is_none(cls, value: object) -> object:
        # `KEY=` in .env arrives as "", which should mean "not configured"
        return None if value == "" else value

    @field_validator("telegram_allowed_users", mode="before")
    @classmethod
    def _split_ids(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        if isinstance(value, int):
            return [value]
        return value

    @property
    def langfuse_enabled(self) -> bool:
        return self.langfuse_public_key is not None and self.langfuse_secret_key is not None


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance; call `get_settings.cache_clear()` in tests."""
    return Settings()
