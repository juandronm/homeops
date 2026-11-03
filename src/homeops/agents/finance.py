"""Finance agent: the household's monthly budget and how spending is going.

    user text -> agent (picks a tool) -> tools (run it, code writes the reply)

Same loop as the meals agent, but every tool's reply is written by code: the
model only chooses the tool, it never retells amounts of money.
"""

import logging
import re
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, ValidationError

from homeops.agents.inventory import (
    Context,
    Sessions,
    _json,
    _last_user_text,
    _needs_tool,
    after_tools,
    openai_tools,
    recent,
    route,
)
from homeops.tools.expiry import default_table
from homeops.tools.finance import (
    MONTHS,
    SPENDING_OF,
    GetBudgetStatusArgs,
    SetBudgetArgs,
    budget_status,
    format_status,
    set_budget,
)
from homeops.tools.matching import contains
from homeops.tools.report import GetMonthlyReportArgs, format_report, monthly_report
from homeops.vision.draft import format_euros

logger = logging.getLogger(__name__)

FINANCE_TOOLS: dict[str, type[BaseModel]] = {
    "set_budget": SetBudgetArgs,
    "get_budget_status": GetBudgetStatusArgs,
    "get_monthly_report": GetMonthlyReportArgs,
}

SYSTEM = """\
You are HomeOps, the budget assistant of a family in Spain.
Reply in Spanish, briefly, in plain text without Markdown. Talk to the user as "tú".

Use the tools, and never guess an amount:
- the user gives a spending limit ("el presupuesto es 400 €", "quiero gastar 350 en enero")
  -> set_budget with that amount, and the month only if they named one
- a limit on one kind of food ("50 € para carne", "máximo 30 en bebidas")
  -> set_budget with that amount and its category
- "¿cómo voy de presupuesto?", "¿cuánto he gastado?", "¿me queda dinero?" -> get_budget_status
- "el informe del mes", "¿cuánto gasté en octubre?", "¿en qué se me va el dinero?"
  -> get_monthly_report, with the month only if they named one
If the user wants a budget but gives no amount, ask how much.
"""

NO_TOOL_NUDGE = (
    "[HomeOps check, not from the user] No tool ran for my last message, so nothing was saved "
    "and nothing was looked up. If it is about the budget or spending, call the right tool now. "
    "If not, just answer it again."
)


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def said_month(month: int, said: str) -> bool:
    """A month counts only when the user named it: «350 en enero», not just «350»."""
    return contains(said, MONTHS[month - 1])


def said_category(category: str, said: str) -> bool:
    """«50 € para carne»: the category must be in the user's words, by name or by a food in it.

    The food is found with the shelf-life table's keywords, as receipt lines are («leche»).
    """
    if any(contains(said, word) for word in category.split() if word != "y"):
        return True
    food = default_table().match(said)
    return food is not None and SPENDING_OF.get(food.category) == category


def said_amount(amount: float, said: str) -> bool:
    """The small model invents limits: 400 must be in the user's words.

    Each number is read both ways ("1.000,50" Spanish, "1,000.50" English), since both are typed.
    """
    for n in re.findall(r"\d[\d.,]*", said):
        for text in (n.replace(".", "").replace(",", "."), n.replace(",", "")):
            try:
                if float(text) == amount:
                    return True
            except ValueError:  # "1,2,3"
                pass
    return False


class FinanceAgent:
    def __init__(
        self, model: BaseChatModel, sessions: Sessions, *, history: int = 6, max_steps: int = 3
    ) -> None:
        self.model = model
        self.sessions = sessions
        self.history = history
        self.recursion_limit = 2 * max_steps + 1  # each step is an agent + a tools node
        self.graph = self._build().compile()

    def _build(self) -> StateGraph[State, Context, State, State]:
        def agent(state: State) -> dict[str, Any]:
            llm = self.model.bind_tools(openai_tools(FINANCE_TOOLS))
            prompt: list[AnyMessage] = [SystemMessage(SYSTEM)]
            prompt += recent(state["messages"], self.history)
            reply = llm.invoke(prompt)
            if isinstance(reply, AIMessage) and _needs_tool(reply, state["messages"]):
                logger.info("no tool call behind %r: asking again", reply.text)
                reply = llm.invoke([*prompt, reply, HumanMessage(NO_TOOL_NUDGE)])
            return {"messages": [reply]}

        def tools(state: State, runtime: Runtime[Context]) -> dict[str, Any]:
            last = state["messages"][-1]
            assert isinstance(last, AIMessage)
            said = _last_user_text(state["messages"])
            # «50 € para carne», then «mejor 60»: the category was named one message before
            asked = [m.text for m in state["messages"] if isinstance(m, HumanMessage)]
            lately = " ".join(asked[-2:])
            results: list[AnyMessage] = []
            shown: str | None = None
            for c in last.tool_calls:
                hid = runtime.context.household_id
                content, text = self._call(c["name"], c["args"], hid, said, lately)
                results.append(ToolMessage(content, tool_call_id=c["id"], name=c["name"]))
                shown = text or shown
            if shown:
                results.append(AIMessage(shown))  # the reply, as code wrote it; ends the turn
            return {"messages": results}

        graph = StateGraph(State, context_schema=Context)
        graph.add_node("agent", agent)
        graph.add_node("tools", tools)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", route, ["tools", END])
        graph.add_conditional_edges("tools", after_tools, ["agent", END])
        return graph

    def _call(
        self, name: str, raw_args: dict[str, Any], hid: int, said: str, lately: str = ""
    ) -> tuple[str, str | None]:
        """Run one tool call: (result for the model, the reply). Errors go back to the model."""
        schema = FINANCE_TOOLS.get(name)
        if schema is None:
            return _json({"error": f"unknown tool {name}", "tools": sorted(FINANCE_TOOLS)}), None
        try:
            args = schema.model_validate(raw_args)
        except ValidationError as exc:
            problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
            return _json({"error": "invalid arguments", "problems": problems}), None
        if isinstance(args, SetBudgetArgs) and not said_amount(args.amount, said):
            return _json({"error": "the user did not say that amount; ask how much"}), None
        category = args.category if isinstance(args, SetBudgetArgs) else None
        if category and not said_category(category, lately or said):
            # Saving it for the whole month instead would be worse: «100 para limpieza»
            return _json({"error": "the user named no food category; ask which one"}), None
        if (
            isinstance(args, SetBudgetArgs | GetMonthlyReportArgs)
            and args.month
            and not said_month(args.month, said)
        ):
            args.month = None  # copied from the prompt's example: the user meant this month
        logger.info("tool %s(%s)", name, raw_args)
        try:
            with self.sessions() as session:
                if isinstance(args, GetMonthlyReportArgs):
                    report = monthly_report(session, hid, args.month)
                elif isinstance(args, SetBudgetArgs):
                    result = set_budget(session, hid, args)
                else:
                    result = budget_status(session, hid)
        except Exception:
            logger.exception("tool %s failed", name)
            return _json({"error": f"{name} failed and changed nothing; try again"}), None
        if isinstance(args, GetMonthlyReportArgs):
            month = MONTHS[report.status.month.month - 1]
            text = f"{format_report(report)}\n\n📈 Con gráfico: /informe {month}"
            return _json(report.model_dump(mode="json")), text
        text = format_status(result)
        if isinstance(args, SetBudgetArgs) and args.category:
            named = MONTHS[result.month.month - 1]
            saved = f"✅ {args.category} en {named}: {format_euros(args.amount)} € como máximo."
            text = f"{saved}\n{text}"
        return _json(result.model_dump(mode="json")), text
