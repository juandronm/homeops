"""Tool schemas for the tool-calling benchmark.

They mirror tools the agents will get in later phases (README, "The agents"),
so the benchmark measures the kind of calls HomeOps will really make.
"""

from typing import Any, Literal

from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field

Unit = Literal["g", "kg", "ml", "l", "unit"]
Location = Literal["fridge", "freezer", "pantry"]
Store = Literal["mercadona", "carrefour", "dia", "lidl"]
Category = Literal["groceries", "cleaning", "personal_care", "household", "other"]


class NewItem(BaseModel):
    name: str = Field(description="Product name, as the user said it")
    quantity: float = Field(gt=0)
    unit: Unit


class AddItems(BaseModel):
    """Add bought products to the household pantry."""

    items: list[NewItem] = Field(min_length=1)
    location: Location | None = Field(default=None, description="Where the items are stored")


class ConsumeItem(BaseModel):
    """Mark a pantry product as used up, fully or partly."""

    name: str
    quantity: float | None = Field(default=None, gt=0, description="Omit if all of it was used")
    unit: Unit | None = None


class GetExpiring(BaseModel):
    """List pantry items that expire within the next `days` days."""

    days: int = Field(ge=0, le=60)


class SearchProducts(BaseModel):
    """Search a supermarket catalogue for products and prices."""

    store: Store
    query: str = Field(description="What to search for")


class GetBudgetStatus(BaseModel):
    """Show budget vs. actual spending for a month, optionally for one category."""

    month: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}$", description="YYYY-MM")
    category: Category | None = None


class LogExpense(BaseModel):
    """Record money the household spent."""

    amount: float = Field(gt=0, description="Amount in EUR")
    category: Category
    store: str | None = None
    date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD")


TOOLS: dict[str, type[BaseModel]] = {
    "add_items": AddItems,
    "consume_item": ConsumeItem,
    "get_expiring": GetExpiring,
    "search_products": SearchProducts,
    "get_budget_status": GetBudgetStatus,
    "log_expense": LogExpense,
}


def openai_tools() -> list[dict[str, Any]]:
    """Tool definitions with snake_case names, ready for `bind_tools`."""
    tools = []
    for name, schema in TOOLS.items():
        tool = convert_to_openai_tool(schema)
        tool["function"]["name"] = name
        tools.append(tool)
    return tools
