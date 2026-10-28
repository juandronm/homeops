from typing import Any

import pytest
from langchain_core.messages import AIMessage

from evals.benchmarks.tool_calling import Case, CaseResult, load_cases, score, summarise
from evals.benchmarks.tools import TOOLS, openai_tools


def reply(*calls: tuple[str, dict[str, Any]]) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[{"name": n, "args": a, "id": str(i)} for i, (n, a) in enumerate(calls)],
    )


def test_dataset_has_20_cases_with_known_tools_and_args() -> None:
    cases = load_cases()

    assert len(cases) == 20
    assert len({c.id for c in cases}) == 20
    assert sum(c.tool is None for c in cases) >= 2
    for case in cases:
        if case.tool is not None:
            fields = TOOLS[case.tool].model_fields
            assert set(case.args) <= set(fields), case.id


def test_tool_names_are_snake_case() -> None:
    assert [t["function"]["name"] for t in openai_tools()] == list(TOOLS)


def test_correct_call_passes() -> None:
    case = Case(
        "c",
        "Busca pañales en Carrefour",
        "search_products",
        {"store": "carrefour", "query": "panal|diaper"},
    )

    result = score(case, reply(("search_products", {"store": "carrefour", "query": "Pañales"})))

    assert result.passed


def test_item_list_and_accents_match() -> None:
    case = Case("c", "...", "add_items", {"items": ["atun|tuna"], "location": "pantry"})
    args = {
        "items": [{"name": "Atún en lata", "quantity": 3, "unit": "unit"}],
        "location": "pantry",
    }

    assert score(case, reply(("add_items", args))).passed


def test_wrong_tool_fails() -> None:
    case = Case("c", "...", "get_expiring", {"days": 7})

    result = score(case, reply(("get_budget_status", {})))

    assert not result.correct_tool
    assert not result.passed


def test_schema_violation_fails_valid_args() -> None:
    case = Case("c", "...", "get_expiring", {})

    result = score(case, reply(("get_expiring", {"days": "a week"})))

    assert result.correct_tool
    assert not result.valid_args
    assert not result.passed


def test_wrong_arg_value_fails_key_args() -> None:
    case = Case("c", "...", "get_expiring", {"days": 7})

    result = score(case, reply(("get_expiring", {"days": 3})))

    assert result.valid_args and result.correct_tool
    assert not result.key_args


def test_no_tool_expected() -> None:
    case = Case("c", "Gracias", None)

    assert score(case, AIMessage("De nada")).passed
    assert not score(case, reply(("get_expiring", {"days": 1}))).passed


def test_unparseable_call_fails() -> None:
    case = Case("c", "...", "get_expiring", {})
    bad = AIMessage(
        "",
        invalid_tool_calls=[{"name": "get_expiring", "args": "{days:", "id": "1", "error": "x"}],
    )

    result = score(case, bad)

    assert not result.valid_args
    assert not result.passed


def test_summary_rates() -> None:
    results = [
        CaseResult("a", "t", ["t"], True, True, True, latency_s=1.0),
        CaseResult("b", "t", ["t"], False, True, True, latency_s=3.0),
        CaseResult("c", None, [], True, True, True, latency_s=2.0),
        CaseResult("d", "t", [], True, False, True, latency_s=2.0),
    ]

    summary = summarise(results)

    assert summary["pass_rate"] == pytest.approx(0.5)
    assert summary["valid_json_rate"] == pytest.approx(0.5)  # only cases with calls
    assert summary["correct_tool_rate"] == pytest.approx(0.75)
    assert summary["latency_median_s"] == 2.0
