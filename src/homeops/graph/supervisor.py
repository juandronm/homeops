"""HomeOps supervisor: picks the specialist agent for each message.

    user text -> supervisor (route) -> inventory | meals -> reply

The supervisor is one small structured-output call (`Route`), not a tool
loop, so it costs a fraction of a second. It is skipped when the answer is
already known: a receipt waiting for confirmation always goes to inventory.
If the model's answer cannot be read, the message goes to inventory, which
is what HomeOps did before it had a supervisor.

The inventory agent's own graph is added as a subgraph node, so its tools,
guards and benchmark are unchanged. One checkpointer, on this graph, keeps
the whole conversation per chat thread.
"""

import logging
from typing import Any, get_args

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from homeops.agents.inventory import Context, InventoryAgent, PendingReceipt, Turn
from homeops.graph.state import Agent, HouseholdState
from homeops.llm.structured import StructuredOutputError, structured_call

logger = logging.getLogger(__name__)

AGENTS: tuple[Agent, ...] = get_args(Agent)
FALLBACK: Agent = "inventory"


class Route(BaseModel):
    """Which agent handles the user's last message."""

    agent: Agent = Field(description="inventory or meals")


ROUTER = """\
You route messages for HomeOps, a household assistant for a family in Spain.
Pick the agent that should answer the user's LAST message:
- inventory: the food at home (fridge, freezer, cupboards): bought, ate, used or threw
  something away, "¿tengo ...?", how much is left, what expires, supermarket receipts.
  Also greetings, thanks and small talk.
- meals: meal plans and menus, what to cook or eat, recipes, cooking ideas, the family's
  diets, allergies, dislikes and nutrition goals, the shopping list for a plan.
  Asking what to cook or eat is meals, even when it is "with what I have at home".
A short follow-up ("la entera", "sí", "2 kg", "¿y mañana?") goes to the agent that
answered just before: {previous}.
Reply with JSON only."""

MEALS_SOON = (
    "🥗 Pronto podré planificar los menús de la semana. De momento llevo la despensa: "
    "dime qué compras, qué gastas o pregúntame qué caduca."
)


def _transcript(messages: list[AnyMessage], limit: int) -> str:
    """The last few user / assistant lines, as plain text for the router."""
    lines = []
    for message in messages:
        if isinstance(message, HumanMessage):
            lines.append(f"user: {message.text}")
        elif isinstance(message, AIMessage) and message.text and not message.tool_calls:
            lines.append(f"assistant: {message.text}")
    return "\n".join(lines[-limit:])


class HomeOps:
    """The household assistant: supervisor + specialist agents, one thread per chat."""

    def __init__(
        self,
        model: BaseChatModel,
        inventory: InventoryAgent,
        *,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        history: int = 6,
    ) -> None:
        self.model = model
        self.inventory = inventory
        self.history = history
        # the inventory loop plus the supervisor and its answer node
        self.recursion_limit = inventory.recursion_limit + 2
        self.graph = self._build().compile(checkpointer=checkpointer)

    # ------------------------------------------------------------- routing

    def route(self, state: HouseholdState) -> Agent:
        if state.get("receipt"):
            return "inventory"  # corrections and «sí» / «no» to the pending receipt
        previous = state.get("route") or FALLBACK
        prompt = [
            SystemMessage(ROUTER.format(previous=previous)),
            HumanMessage(_transcript(state["messages"], self.history)),
        ]
        try:
            return structured_call(prompt, Route, model=self.model, max_retries=1).agent
        except StructuredOutputError:
            logger.warning("router gave no valid route: using %s", FALLBACK)
            return FALLBACK

    # --------------------------------------------------------------- graph

    def _build(self) -> StateGraph[HouseholdState, Context, HouseholdState, HouseholdState]:
        def supervisor(state: HouseholdState) -> dict[str, Any]:
            agent = self.route(state)
            logger.info("route -> %s", agent)
            return {"route": agent}

        def meals(state: HouseholdState) -> dict[str, Any]:
            return {"messages": [AIMessage(MEALS_SOON)]}

        def pick(state: HouseholdState) -> str:
            return state.get("route") or FALLBACK

        graph = StateGraph(HouseholdState, context_schema=Context)
        graph.add_node("supervisor", supervisor)
        graph.add_node("inventory", self.inventory.graph)
        graph.add_node("meals", meals)
        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges("supervisor", pick, list(AGENTS))
        for agent in AGENTS:
            graph.add_edge(agent, END)
        return graph

    # -------------------------------------------------------------- public
    # Same calls as InventoryAgent, so the bot does not care which one it talks to.

    @staticmethod
    def _config(thread: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread}}

    def pending(self, thread: str) -> PendingReceipt | None:
        raw = self.graph.get_state(self._config(thread)).values.get("receipt")
        return PendingReceipt.model_validate(raw) if raw else None

    def set_pending(
        self, thread: str, pending: PendingReceipt | None, *, note: str | None = None
    ) -> None:
        """Store (or clear) the pending receipt; `note` tells the agents what happened."""
        update: dict[str, Any] = {"receipt": pending.model_dump(mode="json") if pending else None}
        if note:
            update["messages"] = [AIMessage(note)]
            update["route"] = "inventory"  # a follow-up to the note is about the receipt
        self.graph.update_state(self._config(thread), update, as_node="inventory")

    def chat(self, thread: str, household_id: int, text: str) -> Turn:
        config = self._config(thread) | {"recursion_limit": self.recursion_limit}
        before = self.pending(thread)
        state = self.graph.invoke(
            {"messages": [HumanMessage(text)]}, config, context=Context(household_id)
        )
        last = state["messages"][-1]
        reply = last.text if isinstance(last, AIMessage) and not last.tool_calls else ""
        raw = state.get("receipt")
        after = PendingReceipt.model_validate(raw) if raw else None
        return Turn(reply=reply.strip(), before=before, after=after)
