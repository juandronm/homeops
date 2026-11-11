"""Run every benchmark and print one report card per agent.

    uv run python -m evals.run_evals [--skip meal_plans,product_matching]

Each benchmark keeps its own pass threshold and saves its own report; this
only runs them in turn (same model and settings as `.env`) and sums up.
Exits 1 if any benchmark fails or crashes. Needs Ollama and Postgres
(product_matching also a synced Mercadona catalogue), so it runs locally,
not in CI: CI runs the scorers' unit tests in `tests/evals/`.
Takes ~30 min; meal_plans alone is ~15, receipts ~10.
"""

import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from evals.benchmarks.ollama import REPORTS_DIR

# (agent, benchmark module, headline metrics from its report summary)
BENCHMARKS: list[tuple[str, str, list[str]]] = [
    ("Supervisor", "routing", ["pass_rate"]),
    ("All agents", "tool_calling", ["pass_rate", "valid_json_rate", "correct_tool_rate"]),
    ("Inventory", "inventory_agent", ["pass_rate"]),
    ("Inventory", "receipts", ["item_recall", "item_precision", "quantity_rate", "price_rate"]),
    ("Meals", "meal_plans", ["allergy_adherence", "planned_rate", "judge_score_mean"]),
    ("Procurement", "product_matching", ["precision_at_1"]),
    ("Finance", "finance_agent", ["pass_rate"]),
]


def latest_summary(name: str, since: float, reports: Path = REPORTS_DIR) -> dict[str, Any]:
    """The summary of the newest report `name` saved after `since`, or {}."""
    paths = [p for p in reports.glob(f"{name}-*.json") if p.stat().st_mtime >= since]
    if not paths:
        return {}
    newest = max(paths, key=lambda p: p.stat().st_mtime)
    summary: dict[str, Any] = json.loads(newest.read_text("utf-8")).get("summary", {})
    return summary


def shown(metric: str, value: Any) -> str:
    if value is None:
        return "-"
    return str(value) if metric == "judge_score_mean" else f"{value:.1%}"  # judge is 1-5


def run(name: str) -> tuple[bool, dict[str, Any], float]:
    """Run one benchmark: (passed, its summary, seconds). A crash is a fail."""
    start = time.time()
    try:
        # [] so it does not parse this script's own arguments
        passed = importlib.import_module(f"evals.benchmarks.{name}").main([]) == 0
    except Exception:  # one broken benchmark must not hide the others
        traceback.print_exc()
        passed = False
    return passed, latest_summary(name, start), time.time() - start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--skip", default="", help="comma-separated benchmarks to leave out")
    args = parser.parse_args(argv)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    unknown = skip - {name for _, name, _ in BENCHMARKS}
    if unknown:
        parser.error(f"unknown benchmark: {', '.join(sorted(unknown))}")

    rows = []
    for agent, name, metrics in BENCHMARKS:
        if name in skip:
            continue
        print(f"\n=== {name} ===", flush=True)
        passed, summary, seconds = run(name)
        headline = ", ".join(f"{m} {shown(m, summary.get(m))}" for m in metrics)
        rows.append((agent, name, "PASS" if passed else "FAIL", headline, seconds))

    print("\nReport card:")
    for agent, name, verdict, headline, seconds in rows:
        print(f"  {verdict}  {agent:<12} {name:<17} {headline}  ({seconds / 60:.1f} min)")
    failed = [name for _, name, verdict, _, _ in rows if verdict == "FAIL"]
    print(f"\n{'FAILED: ' + ', '.join(failed) if failed else 'All passed'}.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
