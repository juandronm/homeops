from langchain_core.messages import AIMessage, HumanMessage

from evals.benchmarks.routing import CaseResult, load_cases, state_for, summarise
from homeops.graph.supervisor import AGENTS


def test_dataset_cases_are_unique_and_route_to_known_agents() -> None:
    cases = load_cases()

    assert len(cases) >= 100
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert case["agent"] in AGENTS, case["id"]
        assert case.get("previous") in (None, *AGENTS), case["id"]
    assert {c["agent"] for c in cases} == set(AGENTS)


def test_state_has_the_history_then_the_message() -> None:
    case = {
        "message": "la entera",
        "previous": "inventory",
        "history": [["user", "Me he bebido la leche"], ["assistant", "¿Cuál?"]],
    }

    state = state_for(case)

    assert [type(m) for m in state["messages"]] == [HumanMessage, AIMessage, HumanMessage]
    assert state["messages"][-1].text == "la entera"
    assert state.get("route") == "inventory"
    assert "cart" not in state
    assert state_for({"message": "quita el 3", "cart": True}).get("cart")


def test_summary_rates_per_group() -> None:
    results = [
        CaseResult("inv-01", "a", "inventory", "inventory", 0.2),
        CaseResult("meal-01", "b", "meals", "inventory", 0.4),
    ]

    summary = summarise(results)

    assert summary["pass_rate"] == 0.5
    assert (summary["inv_rate"], summary["meal_rate"]) == (1, 0)
    assert summary["latency_max_s"] == 0.4
