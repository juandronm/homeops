"""Receipt-parsing benchmark on the synthetic receipts.

    uv run python -m evals.synth_receipts          # (re)generate the dataset
    uv run python -m evals.benchmarks.receipts [--limit N] [--threshold 0.9]

Each expected line is matched to a parsed line by product name (preferring
the same price), then checked for the pantry quantity, the line price and
the food flag. A receipt is "perfect" when every line is right and nothing
extra was invented. Pass/fail uses line-level quantity accuracy.
"""

import argparse
import json
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals.benchmarks.ollama import save_report
from homeops.db.models import Unit
from homeops.llm.structured import StructuredOutputError
from homeops.tools.matching import normalise
from homeops.units import compatible, convert
from homeops.vision.receipt import (
    ReceiptLine,
    ReceiptParse,
    line_doubtful,
    pantry_quantity,
    parse_receipt,
)

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "receipts"


@dataclass(slots=True)
class LineResult:
    printed: str
    found: bool = False
    qty_ok: bool = False
    price_ok: bool = False
    food_ok: bool = False
    doubtful: bool = False  # marked ❓ for the user to check
    got: str = ""


@dataclass(slots=True)
class ReceiptResult:
    id: str
    layout: str
    photo: bool
    seconds: float = 0.0
    error: str | None = None
    store_ok: bool = False
    date_ok: bool = False
    total_ok: bool = False
    totals_match: bool | None = None
    extra_lines: list[str] = field(default_factory=list)
    lines: list[LineResult] = field(default_factory=list)

    @property
    def perfect(self) -> bool:
        return (
            self.error is None
            and self.total_ok
            and not self.extra_lines
            and all(ln.found and ln.qty_ok and ln.price_ok and ln.food_ok for ln in self.lines)
        )


def _qty_ok(line: ReceiptLine, accept: list[list[Any]]) -> bool:
    quantity, unit = pantry_quantity(line)
    for value, unit_name in accept:
        target = Unit(unit_name)
        if compatible(unit, target):
            got = float(convert(Decimal(str(quantity)), unit, target))
            if abs(got - value) <= 0.01 * value + 0.001:
                return True
    return False


def score(label: dict[str, Any], parse: ReceiptParse) -> ReceiptResult:
    receipt = parse.receipt
    result = ReceiptResult(label["id"], label["layout"], label["photo"], parse.seconds)
    result.store_ok = label["store"].lower() in normalise(receipt.store or "")
    result.date_ok = receipt.purchase_date == datetime.fromisoformat(label["when"]).date()
    result.total_ok = receipt.total is not None and abs(receipt.total - label["total"]) < 0.01
    result.totals_match = parse.totals_match

    unused = list(receipt.lines)
    for expected in label["lines"]:
        line = LineResult(expected["printed"])
        pattern = re.compile(expected["match"])
        candidates = [p for p in unused if pattern.search(normalise(f"{p.name} {p.text}"))]
        same_price = [
            p
            for p in candidates
            if p.line_total is not None and abs(p.line_total - expected["line_total"]) < 0.011
        ]
        pick = next(iter(same_price or candidates), None)
        if pick is not None:
            unused.remove(pick)
            quantity, unit = pantry_quantity(pick)
            line.found = True
            line.got = f"{pick.name}: {quantity:g} {unit.value}, {pick.line_total}"
            line.qty_ok = not expected["food"] or _qty_ok(pick, expected["accept"])
            line.price_ok = pick.line_total is not None and (
                abs(pick.line_total - expected["line_total"]) < 0.011
            )
            line.food_ok = pick.is_food == expected["food"]
            line.doubtful = line_doubtful(pick)
        result.lines.append(line)
    result.extra_lines = [p.text for p in unused]
    return result


def summarise(results: list[ReceiptResult]) -> dict[str, Any]:
    lines = [ln for r in results for ln in r.lines]
    parsed = [r for r in results if r.error is None]
    imperfect = [r for r in parsed if not r.perfect]
    predicted = sum(
        len(r.lines) - sum(not ln.found for ln in r.lines) + len(r.extra_lines) for r in parsed
    )

    def rate(values: list[bool]) -> float | None:
        return sum(values) / len(values) if values else None

    def group(pred: Any) -> float | None:
        return rate([ln.qty_ok for r in results if pred(r) for ln in r.lines])

    seconds = [r.seconds for r in parsed]
    return {
        "receipts": len(results),
        "lines": len(lines),
        "perfect_receipt_rate": rate([r.perfect for r in results]),
        # recall: printed lines it found; precision: lines it returned that are printed
        "item_recall": rate([ln.found for ln in lines]),
        "item_precision": (
            sum(ln.found for r in parsed for ln in r.lines) / predicted if predicted else None
        ),
        "quantity_rate": rate([ln.qty_ok for ln in lines]),
        "price_rate": rate([ln.price_ok for ln in lines]),
        "food_flag_rate": rate([ln.food_ok for ln in lines]),
        "store_rate": rate([r.store_ok for r in results]),
        "date_rate": rate([r.date_ok for r in results]),
        "total_rate": rate([r.total_ok for r in results]),
        # Of the receipts with any mistake, how many the totals check flagged
        "errors_flagged_rate": rate([r.totals_match is False for r in imperfect]),
        # Of the lines with a wrong quantity, how many were marked ❓ (or the receipt flagged)
        "wrong_qty_flagged_rate": rate(
            [
                ln.doubtful or r.totals_match is False
                for r in results
                for ln in r.lines
                if ln.found and not ln.qty_ok
            ]
        ),
        "clean_quantity_rate": group(lambda r: not r.photo),
        "photo_quantity_rate": group(lambda r: r.photo),
        "latency_median_s": round(statistics.median(seconds), 1) if seconds else None,
        "latency_max_s": round(max(seconds), 1) if seconds else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args(argv)

    labels = [json.loads(line) for line in (args.dataset / "labels.jsonl").open(encoding="utf-8")]
    labels = labels[: args.limit]
    print(f"Receipt benchmark: {len(labels)} receipts")

    results: list[ReceiptResult] = []
    for label in labels:
        try:
            parse = parse_receipt((args.dataset / label["file"]).read_bytes())
            result = score(label, parse)
        except StructuredOutputError as exc:
            result = ReceiptResult(label["id"], label["layout"], label["photo"], error=str(exc))
            result.lines = [LineResult(ln["printed"]) for ln in label["lines"]]
        results.append(result)
        kind = "photo" if result.photo else "clean"
        ok = sum(ln.found and ln.qty_ok and ln.price_ok for ln in result.lines)
        flag = {True: "sum ok", False: "SUM MISMATCH", None: "no total"}[result.totals_match]
        print(
            f"  {'PASS' if result.perfect else 'FAIL'} {result.id} {result.layout:<9} {kind:<5} "
            f"{result.seconds:5.1f}s  lines {ok}/{len(result.lines)}  {flag}"
            + (f"  ERROR {result.error}" if result.error else ""),
            flush=True,
        )

    print("\nMistakes:")
    for r in results:
        for ln in r.lines:
            if not (ln.found and ln.qty_ok and ln.price_ok and ln.food_ok):
                what = [k for k in ("found", "qty_ok", "price_ok", "food_ok") if not getattr(ln, k)]
                print(f"  {r.id} {ln.printed:<22} wrong {','.join(what):<18} got: {ln.got or '-'}")
        for extra in r.extra_lines:
            print(f"  {r.id} extra line invented: {extra}")

    summary = summarise(results)
    print("\nSummary:")
    for key, value in summary.items():
        percent = key.endswith(("_rate", "_recall", "_precision"))
        shown = f"{value:.1%}" if percent and value is not None else value
        print(f"  {key:<24} {shown}")

    path = save_report(
        "receipts",
        {
            "threshold": args.threshold,
            "summary": summary,
            "results": [asdict(r) | {"perfect": r.perfect} for r in results],
        },
    )
    ok = (summary["quantity_rate"] or 0) >= args.threshold
    print(
        f"\n{'OK' if ok else 'BELOW THRESHOLD'}: quantity accuracy "
        f"{summary['quantity_rate']:.0%} (need {args.threshold:.0%}). Report: {path}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
