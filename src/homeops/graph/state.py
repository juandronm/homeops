"""State shared by the supervisor and every specialist agent.

Specialists are subgraphs: they read and write the keys they share with this
state (the inventory agent: `messages` and `receipt`), and LangGraph merges
their results back. Later phases add their own keys here (meal plan, cart,
budget status, pending approvals).
"""

from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Agent = Literal["inventory", "meals", "finance"]


class HouseholdState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    receipt: NotRequired[dict[str, Any] | None]  # PendingReceipt as JSON, owned by inventory
    cart: NotRequired[dict[str, Any] | None]  # PendingCart as JSON, owned by meals
    route: NotRequired[Agent | None]  # the agent that answered the last message
