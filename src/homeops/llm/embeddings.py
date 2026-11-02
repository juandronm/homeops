"""Text embeddings (bge-m3) from Ollama's native API.

The native `/api/embed`, not the OpenAI-compatible one, because only it takes
`num_gpu`: with EMBED_DEVICE=cpu no layer goes to the GPU, which stays with
qwen3:8b. Ollama still counts bge-m3 as a loaded model, so with
OLLAMA_MAX_LOADED_MODELS=1 every embedding unloads qwen3:8b and the next chat
message waits ~4 s for it (measured); set it to 2.
"""

from collections.abc import Callable

import httpx

from homeops.config import Settings, get_settings

Embedder = Callable[[list[str]], list[list[float]]]


def embed(texts: list[str], *, settings: Settings | None = None) -> list[list[float]]:
    """One vector per text, in order."""
    if not texts:
        return []
    settings = settings or get_settings()
    payload: dict[str, object] = {"model": settings.embed_model, "input": texts}
    if settings.embed_device == "cpu":
        payload["options"] = {"num_gpu": 0}
    root = settings.llm_base_url.rstrip("/").removesuffix("/v1")
    response = httpx.post(f"{root}/api/embed", json=payload, timeout=settings.llm_timeout_seconds)
    response.raise_for_status()
    vectors: list[list[float]] = response.json()["embeddings"]
    if len(vectors) != len(texts):
        raise ValueError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
    return vectors
