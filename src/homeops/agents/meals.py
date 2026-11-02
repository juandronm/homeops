"""Meals agent: the family's food profiles and the weekly meal plan.

    user text -> agent (picks tools) -> tools (run them) -> agent -> ... -> reply

Same loop as the inventory agent, with its own tools. It runs as a subgraph
of the supervisor and shares only `messages` with it. A new plan is sent to
the user exactly as `plan_week` wrote it: 14 dishes are too many to leave to
the model's retelling.
"""

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, ValidationError

from homeops.agents.inventory import (
    Context,
    Sessions,
    _json,
    _last_user_text,
    _needs_tool,
    openai_tools,
    recent,
)
from homeops.llm.structured import StructuredOutputError
from homeops.tools.matching import contains, normalise
from homeops.tools.meals import (
    WEEKDAYS,
    GetMealPlanArgs,
    GetShoppingListArgs,
    PlanWeekArgs,
    PlanWeekResult,
    get_meal_plan,
    get_shopping_list,
    plan_week,
)
from homeops.tools.members import (
    GetMemberProfilesArgs,
    SetMemberProfileArgs,
    get_member_profiles,
    set_member_profile,
)
from homeops.tools.pantry import household_today

logger = logging.getLogger(__name__)

MEAL_TOOLS: dict[str, type[BaseModel]] = {
    "get_member_profiles": GetMemberProfilesArgs,
    "set_member_profile": SetMemberProfileArgs,
    "plan_week": PlanWeekArgs,
    "get_meal_plan": GetMealPlanArgs,
    "get_shopping_list": GetShoppingListArgs,
}

SYSTEM = """\
You are HomeOps, the meals assistant of a family in Spain. Today is {today} ({weekday}).
Reply in Spanish, briefly (one to three sentences), in plain text without Markdown.
Talk to the user as "tú". Do not end with a question unless you need an answer.

Use the tools, and never guess:
- someone's diet, allergy, intolerance, a food they dislike or a calorie/protein target
  -> set_member_profile with that person's name, one call per person
- "¿quién es alérgico a ...?", "¿qué no le gusta a ...?", the family's diets -> get_member_profiles
- plan the week, a new menu, "¿qué comemos esta semana?" -> plan_week; fill wishes only
  with a special request the user made, never with the request itself
- what to eat or cook today, tomorrow or on a given day, "¿qué hay en el menú?" -> get_meal_plan
  with that day ("¿qué ceno mañana?" -> day="mañana");
  if there is no plan, offer to make one. Always call it: never answer about the plan
  from earlier messages. If it gives allergy_warnings, say which dish is not safe for whom
  and offer a new plan; never present that dish as fine.
- what to buy, the shopping list, "¿qué tengo que comprar?" -> get_shopping_list;
  list every item it gives, separated by commas
If the user talks about themselves ("soy vegetariano") and you do not know their name, ask it.
If a tool answers "ambiguous", ask which of the candidates the user means.
Never say something was saved unless a tool did it.
Step-by-step recipes are not ready yet.
"""

NO_TOOL_NUDGE = (
    "[HomeOps check, not from the user] No tool ran for my last message, so nothing was saved "
    "and nothing was looked up. If it is about someone's diet, allergies, dislikes or targets, "
    "call the right tool now. If not, just answer it again."
)


def ground(name: str, args: dict[str, Any], said: str) -> dict[str, Any]:
    """Drop plan wishes the user never said: the small model copies examples into them."""
    wishes = args.get("wishes")
    if name == "plan_week" and isinstance(wishes, str):
        words = [w for w in normalise(wishes).split() if len(w) > 3]
        if not any(contains(said, w) for w in words):
            return {k: v for k, v in args.items() if k != "wishes"}
    return args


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
        def agent(state: MessagesState, runtime: Runtime[Context]) -> dict[str, Any]:
            with self.sessions() as session:
                today = household_today(session, runtime.context.household_id)
            llm = self.model.bind_tools(openai_tools(MEAL_TOOLS))
            system = SYSTEM.format(today=today.isoformat(), weekday=WEEKDAYS[today.weekday()])
            prompt: list[AnyMessage] = [SystemMessage(system)]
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
            results: list[AnyMessage] = []
            plan: str | None = None
            said = _last_user_text(state["messages"])
            # Profile changes first: «Lucas es alérgico a X, planifica la semana» must plan with X
            for c in sorted(last.tool_calls, key=lambda c: c["name"] == "plan_week"):
                content, text = self._call(c["name"], ground(c["name"], c["args"], said), hid)
                results.append(ToolMessage(content, tool_call_id=c["id"], name=c["name"]))
                plan = text or plan
            if plan:
                results.append(AIMessage(plan))  # the reply; ends the turn
            return {"messages": results}

        def route(state: MessagesState) -> str:
            last = state["messages"][-1] if state["messages"] else None
            return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

        def after_tools(state: MessagesState) -> str:
            return END if isinstance(state["messages"][-1], AIMessage) else "agent"

        graph = StateGraph(MessagesState, context_schema=Context)
        graph.add_node("agent", agent)
        graph.add_node("tools", tools)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", route, ["tools", END])
        graph.add_conditional_edges("tools", after_tools, ["agent", END])
        return graph

    def _call(self, name: str, raw_args: dict[str, Any], hid: int) -> tuple[str, str | None]:
        """Run one tool call: (result for the model, plan text for the user if one was made).

        Errors go back to the model as JSON so it can recover.
        """
        schema = MEAL_TOOLS.get(name)
        if schema is None:
            return _json({"error": f"unknown tool {name}", "tools": sorted(MEAL_TOOLS)}), None
        try:
            args = schema.model_validate(raw_args)
        except ValidationError as exc:
            problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
            return _json({"error": "invalid arguments", "problems": problems}), None
        logger.info("tool %s(%s)", name, raw_args)
        try:
            with self.sessions() as session:
                match args:
                    case SetMemberProfileArgs():
                        result: Any = set_member_profile(session, hid, args)
                    case GetMemberProfilesArgs():
                        result = get_member_profiles(session, hid)
                    case PlanWeekArgs():
                        result = plan_week(session, hid, args, self.model)
                    case GetMealPlanArgs():
                        result = get_meal_plan(session, hid, args)
                    case GetShoppingListArgs():
                        result = get_shopping_list(session, hid)
                    case _:
                        raise AssertionError(f"no handler for {name}")
        except StructuredOutputError:
            logger.exception("plan_week: no valid plan from the model")
            return _json({"error": "the plan could not be made, try again"}), None
        text = result.text if isinstance(result, PlanWeekResult) else None
        return _json(result), text
