"""The real vision model reads a clean synthetic receipt end to end."""

import json
from pathlib import Path

import pytest

from evals.benchmarks.receipts import score
from homeops.vision.receipt import parse_receipt

pytestmark = pytest.mark.llm

RECEIPTS = Path(__file__).parents[2] / "evals" / "datasets" / "receipts"


def test_clean_receipt_has_no_silent_mistakes() -> None:
    label = json.loads((RECEIPTS / "labels.jsonl").read_text("utf-8").splitlines()[0])

    result = score(label, parse_receipt((RECEIPTS / label["file"]).read_bytes()))

    assert (result.store_ok, result.date_ok, result.total_ok) == (True, True, True)
    assert all(line.found and line.price_ok for line in result.lines)
    assert not result.extra_lines
    # Every quantity is right, or marked ❓ so the user checks it before saving
    assert all(line.qty_ok or line.doubtful for line in result.lines)
