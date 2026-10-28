"""How long a receipt photo waits while Ollama swaps text and vision models.

    uv run python -m evals.benchmarks.model_swap [--cycles 3]

With OLLAMA_MAX_LOADED_MODELS=1 only one model fits in 8 GB, so a photo makes
Ollama unload the text model and load the vision model, and the next chat
message swaps back. Each cycle times: warm text call -> vision call (swap in)
-> text call (swap back). Ollama's own `load_duration` isolates the load time.
"""

import argparse
import base64
import statistics
import struct
import sys
import time
import zlib
from dataclasses import asdict, dataclass
from typing import Any

from evals.benchmarks.ollama import loaded_models, ollama_post, save_report
from homeops.config import get_settings


@dataclass(frozen=True, slots=True)
class Call:
    model: str
    wall_s: float
    load_s: float


def tiny_png(size: int = 64) -> bytes:
    """Grey square PNG, built by hand so no image library is needed."""
    row = b"\x00" + b"\x80" * size  # filter byte + grey pixels
    raw = row * size

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", size, size, 8, 0, 0, 0, 0)  # 8-bit greyscale
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def timed_call(model: str, prompt: str, image: bytes | None = None) -> Call:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": 8, "temperature": 0},
    }
    if image is not None:
        payload["images"] = [base64.b64encode(image).decode()]
    else:
        payload["think"] = False
    started = time.perf_counter()
    data = ollama_post("/api/generate", payload)
    return Call(model, time.perf_counter() - started, data.get("load_duration", 0) / 1e9)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Text <-> vision model swap time")
    parser.add_argument("--text-model", default=settings.llm_model)
    parser.add_argument("--vision-model", default=settings.vision_model)
    parser.add_argument("--cycles", type=int, default=3)
    args = parser.parse_args(argv)

    image = tiny_png()
    text, vision = args.text_model, args.vision_model
    print(f"Model swap benchmark: {text} <-> {vision}, {args.cycles} cycles")

    cycles: list[dict[str, Any]] = []
    vision_gpu: float | None = None
    for i in range(1, args.cycles + 1):
        timed_call(text, "Di hola.")  # make sure the text model is loaded
        warm = timed_call(text, "Di hola.")
        to_vision = timed_call(vision, "Describe this image in one word.", image)
        loaded = {m.name: m for m in loaded_models()}
        if vision in loaded:
            vision_gpu = loaded[vision].gpu_percent
        if text in loaded:
            print(f"  warning: {text} still loaded next to {vision}")
        back = timed_call(text, "Di hola.")
        cycles.append(
            {"warm_text": asdict(warm), "to_vision": asdict(to_vision), "back": asdict(back)}
        )
        print(
            f"  cycle {i}: warm text {warm.wall_s:.2f}s | text->vision {to_vision.wall_s:.2f}s "
            f"(load {to_vision.load_s:.2f}s) | vision->text {back.wall_s:.2f}s "
            f"(load {back.load_s:.2f}s)",
            flush=True,
        )

    def median(step: str, key: str) -> float:
        return round(statistics.median(float(c[step][key]) for c in cycles), 2)

    summary = {
        "warm_text_call_s": median("warm_text", "wall_s"),
        "text_to_vision_s": median("to_vision", "wall_s"),
        "text_to_vision_load_s": median("to_vision", "load_s"),
        "vision_to_text_s": median("back", "wall_s"),
        "vision_to_text_load_s": median("back", "load_s"),
        "vision_model_gpu_percent": round(vision_gpu, 1) if vision_gpu is not None else None,
    }
    print("\nSummary (median):")
    for key, value in summary.items():
        print(f"  {key:<26} {value}")
    path = save_report(
        "model_swap",
        {"text_model": text, "vision_model": vision, "summary": summary, "cycles": cycles},
    )
    print(f"\nReport: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
