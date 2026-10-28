"""Tool-calling benchmark for the local agent model.

    uv run python -m evals.benchmarks.tool_calling [--model qwen3:8b] [--threshold 0.9]

For each prompt in `evals/datasets/tool_calling.jsonl` it checks:
- valid args: every tool call's arguments pass the tool's Pydantic schema
- correct tool: the model called exactly the expected tool (or none)
- key args: the expected argument values are there
A case passes when all three hold. Also reports latency, tokens/s and VRAM.
Exits 1 when the pass rate is below the threshold (Phase 0 exit: 90%).
"""

import argparse
import json
import statistics
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from evals.benchmarks.ollama import (
    VramSampler,
    generation_speed,
    loaded_models,
    save_report,
)
from evals.benchmarks.tools import TOOLS, openai_tools
from homeops.config import get_settings
from homeops.llm import get_chat_model

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "tool_calling.jsonl"

SYSTEM_PROMPT = (
    "You are HomeOps, a household assistant for a family in Spain. "
    "Today is 2026-10-28. Money is in EUR. "
    "Call a tool when the request needs household data or an action; "
    "otherwise answer directly without tools."
)


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    prompt: str
    tool: str | None
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CaseResult:
    id: str
    expected_tool: str | None
    called: list[str]
    valid_args: bool
    correct_tool: bool
    key_args: bool
    latency_s: float = 0.0
    output_tokens: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.valid_args and self.correct_tool and self.key_args


def load_cases(path: Path = DATASET) -> list[Case]:
    with path.open(encoding="utf-8") as f:
        return [Case(**json.loads(line)) for line in f if line.strip()]


# ---------------------------------------------------------------- scoring


def _norm(text: str) -> str:
    """Lowercase, no accents: 'Pañales' -> 'panales'."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _matches(expected: Any, actual: Any) -> bool:
    """Loose match. Strings: any `a|b` alternative is a substring. Numbers: equal.
    List of strings vs list of items: each expected name is in some item's name."""
    if isinstance(expected, bool) or expected is None:
        return bool(expected == actual)
    if isinstance(expected, int | float):
        return isinstance(actual, int | float) and abs(float(actual) - expected) < 1e-6
    if isinstance(expected, str):
        return isinstance(actual, str) and any(
            _norm(alt) in _norm(actual) for alt in expected.split("|")
        )
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return False
        names = [str(a.get("name", "")) if isinstance(a, dict) else str(a) for a in actual]
        return all(any(_matches(e, n) for n in names) for e in expected)
    return bool(expected == actual)


def score(case: Case, reply: AIMessage) -> CaseResult:
    calls = reply.tool_calls
    called = [c["name"] for c in calls] + [
        f"<invalid:{c.get('name')}>" for c in reply.invalid_tool_calls
    ]
    notes: list[str] = []

    valid_args = not reply.invalid_tool_calls
    if reply.invalid_tool_calls:
        notes.append("unparseable tool-call JSON")
    for call in calls:
        schema = TOOLS.get(call["name"])
        if schema is None:
            valid_args = False
            notes.append(f"unknown tool {call['name']}")
            continue
        try:
            schema.model_validate(call["args"])
        except ValidationError as exc:
            valid_args = False
            notes.append(f"{call['name']}: {exc.error_count()} schema errors")

    expected = {case.tool} if case.tool else set()
    correct_tool = set(called) == expected

    key_args = True
    if case.tool and correct_tool:
        good = [
            c for c in calls if all(_matches(v, c["args"].get(k)) for k, v in case.args.items())
        ]
        key_args = bool(good)
        if not key_args:
            notes.append(f"args {calls[0]['args']}")

    return CaseResult(case.id, case.tool, called, valid_args, correct_tool, key_args, notes=notes)


# ---------------------------------------------------------------- running


def run(model: str, cases: list[Case]) -> tuple[list[CaseResult], dict[str, Any]]:
    llm = get_chat_model(model).bind_tools(openai_tools())
    system = SystemMessage(SYSTEM_PROMPT)
    llm.invoke([system, HumanMessage("Hola")])  # warm-up: load the model, fill the cache

    results: list[CaseResult] = []
    with VramSampler() as vram:
        for case in cases:
            started = time.perf_counter()
            reply = llm.invoke([system, HumanMessage(case.prompt)])
            assert isinstance(reply, AIMessage)
            result = score(case, reply)
            result.latency_s = time.perf_counter() - started
            if reply.usage_metadata:
                result.output_tokens = reply.usage_metadata["output_tokens"]
            results.append(result)
            mark = "PASS" if result.passed else "FAIL"
            print(f"  {mark} {case.id:<12} {result.latency_s:5.2f}s  {result.called}", flush=True)
        on_gpu = {m.name: m for m in loaded_models()}.get(model)

    speed = generation_speed(model)
    hardware = {
        "model_size_mb": round(on_gpu.size_mb) if on_gpu else None,
        "model_gpu_percent": round(on_gpu.gpu_percent, 1) if on_gpu else None,
        "gpu_peak_used_mb": vram.peak_mb,
        "gpu_total_mb": vram.total_mb,
        "prompt_tokens_per_s": round(speed.prompt_tokens_per_s, 1),
        "decode_tokens_per_s": round(speed.decode_tokens_per_s, 1),
    }
    return results, hardware


def summarise(results: list[CaseResult]) -> dict[str, Any]:
    n = len(results)
    with_calls = [r for r in results if r.called]
    latencies = [r.latency_s for r in results]
    return {
        "cases": n,
        "pass_rate": sum(r.passed for r in results) / n,
        "valid_json_rate": (
            sum(r.valid_args for r in with_calls) / len(with_calls) if with_calls else None
        ),
        "correct_tool_rate": sum(r.correct_tool for r in results) / n,
        "key_args_rate": sum(r.key_args for r in results) / n,
        "latency_median_s": round(statistics.median(latencies), 2),
        "latency_max_s": round(max(latencies), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--model", default=get_settings().llm_model)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args(argv)

    cases = load_cases(args.dataset)
    print(f"Tool-calling benchmark: {args.model}, {len(cases)} cases")
    results, hardware = run(args.model, cases)
    summary = summarise(results)

    print("\nFailures:")
    for r in results:
        if not r.passed:
            print(f"  {r.id}: expected {r.expected_tool}, got {r.called}; {'; '.join(r.notes)}")
    if all(r.passed for r in results):
        print("  none")

    print("\nSummary:")
    for key, value in {**summary, **hardware}.items():
        shown = f"{value:.0%}" if key.endswith("_rate") and value is not None else value
        print(f"  {key:<22} {shown}")

    path = save_report(
        "tool_calling",
        {
            "model": args.model,
            "threshold": args.threshold,
            "summary": summary,
            "hardware": hardware,
            "results": [asdict(r) | {"passed": r.passed} for r in results],
        },
    )
    ok = summary["pass_rate"] >= args.threshold
    print(
        f"\n{'OK' if ok else 'BELOW THRESHOLD'}: pass rate {summary['pass_rate']:.0%} "
        f"(need {args.threshold:.0%}). Report: {path}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
