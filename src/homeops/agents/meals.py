"""Meals agent: the family's food profiles now, weekly meal plans next.

    user text -> agent (picks tools) -> tools (run them) -> agent -> ... -> reply

Same loop as the inventory agent, with its own tools. It runs as a subgraph
of the supervisor and shares only `messages` with it.
"""

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, ValidationError

from homeops.agents.inventory import Context, Sessions, _json, _needs_tool, openai_tools, recent
from homeops.tools.members import (
    GetMemberProfilesArgs,
    SetMemberProfileArgs,
    get_member_profiles,
    set_member_profile,
)

logger = logging.getLogger(__name__)

MEAL_TOOLS: dict[str, type[BaseModel]] = {
    "get_member_profiles": GetMemberProfilesArgs,
    "set_member_profile": SetMemberProfileArgs,
}

SYSTEM = """\
You are HomeOps, the meals assistant of a family in Spain.
Reply in Spanish, briefly (one to three sentences), in plain text without Markdown.
Talk to the user as "tú".

Use the tools for the family's food profiles, and never guess them:
- someone's diet, allergy, intolerance, a food they dislike or a calorie/protein target
  -> set_member_profile with that person's name, one call per person
- "¿quién es alérgico a ...?", "¿qué no le gusta a ...?", the family's diets -> get_member_profiles
If the user talks about themselves ("soy vegetariano") and you do not know their name, ask it.
If a tool answers "ambiguous", ask which of the candidates the user means.
Never say something was saved unless a tool did it.
Weekly meal plans and recipes are not ready yet: say they are coming soon.
"""

NO_TOOL_NUDGE = (
    "[HomeOps check, not from the user] No tool ran for my last message, so nothing was saved "
    "and nothing was looked up. If it is about someone's diet, allergies, dislikes or targets, "
    "call the right tool now. If not, just answer it again."
)


class MealsAgent:
    def __init__(
        self, model: BaseChatModel, sessions: Sessions, *, history: int = 12, max_steps: int = 4
    ) -> None:
        self.model = model
        self.sessions = sessions
        self.history = history
        self.recursion_limit = 2 * max_steps + 1  # each step is an agent + a tools node
        self.graph = self._build().compile()

    def _build(self) -> StateGraph[MessagesState, Context, MessagesState, MessagesState]:
        def agent(state: MessagesState) -> dict[str, Any]:
            llm = self.model.bind_tools(openai_tools(MEAL_TOOLS))
            prompt: list[AnyMessage] = [SystemMessage(SYSTEM)]
            prompt += recent(state["messages"], self.history)
            reply = llm.invoke(prompt)
            if isinstance(reply, AIMessage) and _needs_tool(reply, state["messages"]):
                logger.info("no tool call behind %r: asking again", reply.text)
                reply = llm.invoke([*prompt, reply, HumanMessage(NO_TOOL_NUDGE)])
            return {"messages": [reply]}

        def tools(state: MessagesState, runtime: Runtime[Context]) -> dict[str, Any]:
            last = state["messages"][-1]
            assert isinstance(last, AIMessage)
            hid = runtime.context.household_id
            results = [
                ToolMessage(
                    self._call(c["name"], c["args"], hid), tool_call_id=c["id"], name=c["name"]
                )
                for c in last.tool_calls
            ]
            return {"messages": results}

        def route(state: MessagesState) -> str:
            last = state["messages"][-1] if state["messages"] else None
            return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

        graph = StateGraph(MessagesState, context_schema=Context)
        graph.add_node("agent", agent)
        graph.add_node("tools", tools)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", route, ["tools", END])
        graph.add_edge("tools", "agent")
        return graph

    def _call(self, name: str, raw_args: dict[str, Any], hid: int) -> str:
        """Run one tool call; errors go back to the model as JSON so it can recover."""
        schema = MEAL_TOOLS.get(name)
        if schema is None:
            return _json({"error": f"unknown tool {name}", "tools": sorted(MEAL_TOOLS)})
        try:
            args = schema.model_validate(raw_args)
        except ValidationError as exc:
            problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
            return _json({"error": "invalid arguments", "problems": problems})
        with self.sessions() as session:
            match args:
                case SetMemberProfileArgs():
                    result: Any = set_member_profile(session, hid, args)
                case _:
                    result = get_member_profiles(session, hid)
        logger.info("tool %s(%s)", name, raw_args)
        return _json(result)
