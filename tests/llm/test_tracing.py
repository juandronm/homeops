from homeops.llm.tracing import named


def test_a_call_inside_an_agent_is_named_after_it() -> None:
    kwargs = {"metadata": {"agent": "meals", "langgraph_node": "agent"}, "name": None}

    assert named(kwargs)["name"] == "meals"
    assert named(kwargs)["metadata"] == kwargs["metadata"]


def test_a_call_outside_the_graph_keeps_its_name() -> None:
    assert named({"metadata": None, "name": None}) == {"metadata": None, "name": None}
    assert named({"metadata": {"ls_provider": "openai"}}) == {"metadata": {"ls_provider": "openai"}}
