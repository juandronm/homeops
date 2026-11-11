import json
from typing import get_args

from evals.benchmarks.finance_agent import DATASET
from homeops.agents.finance import FINANCE_TOOLS
from homeops.tools.finance import Spending


def test_dataset_uses_real_tools_and_categories() -> None:
    cases = [json.loads(line) for line in DATASET.open(encoding="utf-8") if line.strip()]

    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        expect = case["expect"]
        assert expect.get("tool") in (None, *FINANCE_TOOLS), case["id"]
        for month, category, amount in expect.get("budgets", []):
            assert month is None or 1 <= month <= 12, case["id"]
            assert category is None or category in get_args(Spending), case["id"]
            assert amount > 0, case["id"]
    assert {c["expect"].get("tool") for c in cases} >= set(FINANCE_TOOLS)
