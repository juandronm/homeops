"""Helpers for Ollama's native API and the GPU, shared by the benchmarks."""

import json
import shutil
import subprocess
import threading
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any

import httpx

from homeops.config import get_settings

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def native_base_url() -> str:
    """Ollama native API root, from the OpenAI-compatible `LLM_BASE_URL`."""
    return get_settings().llm_base_url.rstrip("/").removesuffix("/v1")


@cache
def _client() -> httpx.Client:
    """One shared connection, so timings do not include connection setup."""
    return httpx.Client(base_url=native_base_url(), timeout=300)


def ollama_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = _client().post(path, json=payload)
    response.raise_for_status()
    data: dict[str, Any] = response.json()
    return data


@dataclass(frozen=True, slots=True)
class LoadedModel:
    name: str
    size_mb: float
    vram_mb: float

    @property
    def gpu_percent(self) -> float:
        return 100.0 * self.vram_mb / self.size_mb if self.size_mb else 0.0


def loaded_models() -> list[LoadedModel]:
    """Models in memory now (`ollama ps`)."""
    response = _client().get("/api/ps")
    response.raise_for_status()
    return [
        LoadedModel(m["name"], m["size"] / 2**20, m.get("size_vram", 0) / 2**20)
        for m in response.json().get("models", [])
    ]


def gpu_memory_mb() -> tuple[float, float] | None:
    """(used, total) MiB on GPU 0 via nvidia-smi, or None if unavailable."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
        used, total = (float(v) for v in out.splitlines()[0].split(","))
    except (subprocess.SubprocessError, ValueError, IndexError):
        return None
    return used, total


class VramSampler:
    """Background thread that tracks peak GPU memory while a block runs."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.peak_mb: float | None = None
        self.total_mb: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "VramSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while True:
            reading = gpu_memory_mb()
            if reading is not None:
                used, self.total_mb = reading
                self.peak_mb = max(self.peak_mb or 0.0, used)
            if self._stop.wait(self.interval_s):
                return


@dataclass(frozen=True, slots=True)
class Speed:
    prompt_tokens_per_s: float
    decode_tokens_per_s: float


def generation_speed(model: str, num_predict: int = 200) -> Speed:
    """Pure prompt/decode speed from Ollama's own timers (no HTTP overhead)."""
    data = ollama_post(
        "/api/generate",
        {
            "model": model,
            "prompt": "Escribe una receta sencilla de tortilla de patatas, paso a paso.",
            "stream": False,
            "think": False,
            "options": {"num_predict": num_predict, "temperature": 0},
        },
    )
    return Speed(
        prompt_tokens_per_s=data["prompt_eval_count"] / (data["prompt_eval_duration"] / 1e9),
        decode_tokens_per_s=data["eval_count"] / (data["eval_duration"] / 1e9),
    )


def save_report(name: str, report: dict[str, Any]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{name}-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
