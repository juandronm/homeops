"""HomeOps: a multi-agent household operations assistant."""

from importlib.metadata import version

__version__ = version("homeops")


def main() -> None:
    from homeops.config import get_settings

    settings = get_settings()
    print(f"HomeOps {__version__}")
    print(f"  LLM server : {settings.llm_base_url}")
    print(f"  Agent model: {settings.llm_model} (context {settings.llm_context_tokens})")
    print(f"  Vision     : {settings.vision_model}")
    print(f"  Embeddings : {settings.embed_model} on {settings.embed_device}")
    print(f"  Langfuse   : {'on' if settings.langfuse_enabled else 'off'}")
