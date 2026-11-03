"""The weekly cart: price the shopping list, show it, let the family fix and approve it.

Same idea as a pending receipt: the cart waits in the conversation until the
user approves (✅ or «sí») or cancels it, and only an approved cart is saved,
for the budget later. Nothing is ever bought or ordered.
"""

import secrets
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from homeops.db.models import Cart as SavedCart
from homeops.db.models import Unit
from homeops.optimisation.cart import Cart, find_offers, optimise, savings
from homeops.providers.base import PriceProvider
from homeops.tools.finance import cart_warning
from homeops.tools.meals import get_shopping_list
from homeops.vision.draft import UNIT_LABEL, format_amount, format_euros

ASK = "¿La apruebo? Responde «sí», o corrige, p. ej. «quita el 3»."
SAVED = "✅ Compra aprobada: {total} €. La guardo para el presupuesto; no compro nada por ti."
CANCELLED = "❌ Compra cancelada; no he guardado nada."


class CartLine(BaseModel):
    item: str  # as the shopping list says it
    store: str
    external_id: str
    name: str
    price: Decimal  # euros per pack; one pack per item for now
    unit_size: Decimal
    unit: Unit
    substitute: bool = False  # the name lacks some of the item's words: the user should check


class PendingCart(BaseModel):
    """A priced cart waiting for the user's ✅, kept in the graph state."""

    key: str = Field(description="Id carried by the chat buttons")
    version: int = Field(default=0, description="Bumped on every correction")
    lines: list[CartLine]
    missing: list[str] = Field(default_factory=list)  # no store sells these
    savings: Decimal | None = None  # vs the best single store; dropped after an edit
    drop: list[int] = Field(default_factory=list)  # lines to remove to fit the budget (1-based)
    message_id: int | None = Field(default=None, description="Chat message showing it")

    @property
    def total(self) -> Decimal:
        return sum((line.price for line in self.lines), Decimal(0))

    @property
    def stores(self) -> list[str]:
        return list(dict.fromkeys(line.store for line in self.lines))

    @classmethod
    def build(cls, cart: Cart, single: Cart) -> "PendingCart":
        lines = [
            CartLine(
                item=line.item,
                store=line.product.store,
                external_id=line.product.external_id,
                name=line.product.name,
                price=line.product.price,
                unit_size=line.product.unit_size,
                unit=line.product.unit,
                substitute=line.substitute,
            )
            for line in cart.lines
        ]
        saved = savings(cart, single)
        return cls(
            key=secrets.token_hex(4),
            lines=lines,
            missing=list(cart.missing),
            savings=saved if saved and saved > 0 else None,
        )

    def remove(self, number: int) -> CartLine:
        """Drop line `number` (1-based, as shown). The saving no longer applies."""
        if not 1 <= number <= len(self.lines):
            raise IndexError(f"no line {number}: the cart has {len(self.lines)}")
        self.savings = None
        return self.lines.pop(number - 1)

    def cheaper(self) -> "PendingCart":
        """The cart without the lines suggested to fit the budget."""
        cart = self.model_copy(deep=True)
        for number in sorted(self.drop, reverse=True):
            cart.remove(number)
        cart.drop = []
        return cart


def lines_to_drop(cart: PendingCart, over: Decimal) -> list[int]:
    """Line numbers to remove so the cart costs `over` less: one line if one is enough
    (the cheapest that is), else the dearest first. [] when only an empty cart would fit."""
    numbered = list(enumerate(cart.lines, start=1))
    enough = [(n, line) for n, line in numbered if line.price >= over]
    if enough:
        picked = [min(enough, key=lambda p: p[1].price)]
    else:
        picked, saved = [], Decimal(0)
        for n, line in sorted(numbered, key=lambda p: p[1].price, reverse=True):
            if saved >= over:
                break
            picked.append((n, line))
            saved += line.price
        if saved < over:
            return []
    if len(picked) == len(cart.lines):
        return []
    return sorted(n for n, _ in picked)


# ------------------------------------------------------------- tool schemas


class PriceShoppingListArgs(BaseModel):
    """Price the shopping list of the saved meal plan in the supermarkets: a cart to approve."""


class CartRemoveLineArgs(BaseModel):
    """Pending cart: drop a line the user does not want to buy."""

    number: int = Field(ge=1, description="Line number in the cart")


class CartConfirmArgs(BaseModel):
    """Pending cart: the user approves it."""

    cheaper: bool = Field(
        default=False, description="true: without the lines suggested to fit the budget"
    )


class CartCancelArgs(BaseModel):
    """Pending cart: the user does not want it; drop it without saving."""


# -------------------------------------------------------------------- tools


def price_shopping_list(
    session: Session,
    household_id: int,
    providers: Sequence[PriceProvider],
    model: BaseChatModel | None = None,
) -> PendingCart | dict[str, Any]:
    """A cart for the plan's shopping list, or the shopping list's own status if there is none."""
    found = get_shopping_list(session, household_id)
    if found["status"] != "found" or not found["to_buy"]:
        return found
    items: list[str] = found["to_buy"]
    cart, single = optimise(items, find_offers(items, providers, model=model))
    return PendingCart.build(cart, single)


def save_cart(session: Session, household_id: int, cart: PendingCart) -> int:
    row = SavedCart(
        household_id=household_id,
        lines=[line.model_dump(mode="json") for line in cart.lines],
        total=cart.total,
        savings=cart.savings,
    )
    session.add(row)
    session.flush()
    return row.id


def approve_cart(session: Session, household_id: int, cart: PendingCart) -> str:
    """Save the approved cart; the reply says so, and warns when it breaks the budget."""
    save_cart(session, household_id, cart)
    saved = SAVED.format(total=format_euros(float(cart.total)))
    warning = cart_warning(session, household_id, cart.total)
    return f"{saved}\n{warning[0]}" if warning else saved


def check_budget(session: Session, household_id: int, cart: PendingCart) -> str | None:
    """The budget note for the cart message; sets `cart.drop` to a cheaper cart that fits."""
    warning = cart_warning(session, household_id, cart.total)
    cart.drop = lines_to_drop(cart, warning[1]) if warning else []
    if warning is None:
        return None
    if not cart.drop:
        return f"{warning[0]}\nNi quitando productos cabe en el presupuesto."
    names = " y ".join(f"«{cart.lines[n - 1].name}»" for n in cart.drop)
    less = sum((cart.lines[n - 1].price for n in cart.drop), Decimal(0))
    return (
        f"{warning[0]}\n💡 Sin {names} ({format_euros(float(less))} € menos) cabe: "
        "pulsa «Aprobar sin esos» o di «sin esos»."
    )


# ------------------------------------------------------------------- output


def _store(name: str) -> str:
    return name.capitalize()


def format_cart(cart: PendingCart, question: str = ASK, note: str | None = None) -> str:
    """Chat message (Spanish) listing the cart and asking for approval."""
    stores = cart.stores
    head = f"🛒 Compra: {format_euros(float(cart.total))} €"
    if stores:
        head += " en " + " y ".join(_store(s) for s in stores)
    rows = [head, ""]
    for n, line in enumerate(cart.lines, start=1):
        size = f"{format_amount(float(line.unit_size))} {UNIT_LABEL[line.unit]}"
        where = f" · {_store(line.store)}" if len(stores) > 1 else ""
        mark = f"≈ {line.name} (por «{line.item}»)" if line.substitute else line.name
        rows.append(f"{n}. {mark} — {size} · {format_euros(float(line.price))} €{where}")
    if not cart.lines:
        rows.append("No queda nada en la compra.")
    if any(line.substitute for line in cart.lines):
        rows += ["", "≈ = no es exactamente lo de la lista: revísalo."]
    if cart.missing:
        rows += ["", f"No lo he encontrado: {', '.join(cart.missing)}."]
    if cart.savings:
        rows += ["", f"💶 Ahorras {format_euros(float(cart.savings))} € repartiendo la compra."]
    if note:
        rows += ["", note]
    rows += ["", question]
    return "\n".join(rows)
