"""Product matching benchmark: shopping-list items -> the right Mercadona product.

    uv run python -m evals.benchmarks.product_matching [--model qwen3:8b] [--only fresh-]

Runs the real pipeline (bge-m3 search in pgvector, then the model's pick) on
the synced catalogue, so it needs Ollama, Postgres and a finished
`uv run python -m homeops.providers.mercadona`. Each case in
`evals/datasets/product_matching.jsonl` lists words the picked name must
contain (`want`) and must not (`avoid`); `none` cases expect no match.
The score is precision@1: how often the one product picked is acceptable.
"""

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evals.benchmarks.ollama import save_report
from homeops.config import get_settings
from homeops.db.session import session_scope
from homeops.llm import get_chat_model
from homeops.providers import MercadonaProvider
from homeops.providers.matching import best_match
from homeops.tools.matching import contains

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "product_matching.jsonl"


@dataclass
class CaseResult:
    id: str
    item: str
    picked: str | None
    passed: bool
    seconds: float


def load_cases(path: Path = DATASET) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def acceptable(case: dict[str, Any], picked: str | None) -> bool:
    if case.get("none"):
        return picked is None
    return (
        picked is not None
        and all(contains(picked, w) for w in case["want"])
        and not any(contains(picked, w) for w in case["avoid"])
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--model", default=get_settings().llm_model)
    parser.add_argument("--only", default=None, help="run cases whose id starts with this")
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    cases = load_cases()
    if args.only:
        cases = [c for c in cases if c["id"].startswith(args.only)]
    model = get_chat_model(args.model, callbacks=[])

    print(f"Product matching benchmark: {len(cases)} cases, {args.model}")
    results = []
    with session_scope() as session:
        provider = MercadonaProvider(session)
        for case in cases:
            start = time.perf_counter()
            product = best_match(provider, case["item"], model=model)
            picked = product.name if product else None
            result = CaseResult(
                case["id"],
                case["item"],
                picked,
                acceptable(case, picked),
                time.perf_counter() - start,
            )
            results.append(result)
            mark = "PASS" if result.passed else "FAIL"
            print(f"  {mark} {result.id:<9} {result.seconds:4.1f}s  {result.item} -> {picked}")

    times = [r.seconds for r in results]
    summary = {
        "cases": len(results),
        "precision_at_1": sum(r.passed for r in results) / len(results),
        "latency_median_s": round(statistics.median(times), 2),
        "latency_max_s": round(max(times), 2),
    }
    print("\nSummary:")
    for key, value in summary.items():
        print(f"  {key:<17} {f'{value:.0%}' if key == 'precision_at_1' else value}")
    path = save_report(
        "product_matching",
        {"model": args.model, "summary": summary, "results": [asdict(r) for r in results]},
    )
    ok = summary["precision_at_1"] >= args.threshold
    print(
        f"\n{'OK' if ok else 'BELOW THRESHOLD'}: {summary['precision_at_1']:.0%} "
        f"(need {args.threshold:.0%}). Report: {path}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
