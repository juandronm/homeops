"""Supervisor routing benchmark: Spanish chat messages -> the agent that should answer.

    uv run python -m evals.benchmarks.routing [--model qwen3:8b] [--only meal-]

Each case in `evals/datasets/routing.jsonl` is a message, optionally with
the conversation before it and the agent that answered last (`previous`),
so short follow-ups («la entera», «¿y mañana?») are tested too. `"cart": true`
means a shopping cart is waiting for approval. Only the
supervisor's route is checked; no agent runs and no database is needed.
"""

import argparse
import json
import statistics
import sys
import time
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from sqlalchemy.orm import Session

from evals.benchmarks.ollama import save_report
from homeops.agents.finance import FinanceAgent
from homeops.agents.inventory import InventoryAgent
from homeops.agents.meals import MealsAgent
from homeops.config import get_settings
from homeops.graph import HomeOps, HouseholdState
from homeops.llm import get_chat_model

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "routing.jsonl"


@dataclass
class CaseResult:
    id: str
    message: str
    want: str
    got: str
    seconds: float

    @property
    def passed(self) -> bool:
        return self.want == self.got


def load_cases(path: Path = DATASET) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def state_for(case: dict[str, Any]) -> HouseholdState:
    messages: list[AnyMessage] = []
    for role, text in case.get("history", []):
        messages.append(HumanMessage(text) if role == "user" else AIMessage(text))
    messages.append(HumanMessage(case["message"]))
    state: HouseholdState = {"messages": messages, "route": case.get("previous")}
    if case.get("cart"):
        state["cart"] = {"key": "benchmark"}  # the router only checks that one is waiting
    return state


def _no_db() -> AbstractContextManager[Session]:
    raise AssertionError("routing needs no database")


def summarise(results: list[CaseResult]) -> dict[str, Any]:
    groups: dict[str, list[bool]] = {}
    for r in results:
        groups.setdefault(r.id.split("-")[0], []).append(r.passed)
    times = [r.seconds for r in results]
    return {
        "cases": len(results),
        "pass_rate": sum(r.passed for r in results) / len(results),
        **{f"{g}_rate": sum(v) / len(v) for g, v in groups.items()},
        "latency_median_s": round(statistics.median(times), 2),
        "latency_max_s": round(max(times), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--model", default=get_settings().llm_model)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--only", default=None, help="run cases whose id starts with this")
    parser.add_argument("--threshold", type=float, default=0.95)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    cases = load_cases(args.dataset)
    if args.only:
        cases = [c for c in cases if c["id"].startswith(args.only)]
    model = get_chat_model(args.model, callbacks=[])
    model.invoke("Hola")  # load the model before timing anything
    homeops = HomeOps(
        model,
        InventoryAgent(model, _no_db),
        MealsAgent(model, _no_db),
        FinanceAgent(model, _no_db),
    )

    print(f"Routing benchmark: {len(cases)} cases, {args.model}")
    results = []
    for case in cases:
        start = time.perf_counter()
        got = homeops.route(state_for(case))
        result = CaseResult(
            case["id"], case["message"], case["agent"], got, time.perf_counter() - start
        )
        results.append(result)
        mark = "PASS" if result.passed else "FAIL"
        extra = "" if result.passed else f"  (want {result.want}, got {result.got})"
        print(f"  {mark} {result.id:<10} {result.seconds:4.2f}s  {result.message}{extra}")

    summary = summarise(results)
    print("\nSummary:")
    for key, value in summary.items():
        shown = f"{value:.0%}" if key.endswith("_rate") else value
        print(f"  {key:<20} {shown}")
    path = save_report(
        "routing",
        {
            "model": args.model,
            "summary": summary,
            "results": [asdict(r) | {"passed": r.passed} for r in results],
        },
    )
    ok = summary["pass_rate"] >= args.threshold
    print(
        f"\n{'OK' if ok else 'BELOW THRESHOLD'}: {summary['pass_rate']:.0%} "
        f"(need {args.threshold:.0%}). Report: {path}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
