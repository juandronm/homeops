"""A parsed receipt waiting for the user to confirm or correct it in chat.

Nothing reaches the pantry until the user says yes. The draft is a plain
Pydantic model, so it can live in the conversation state between messages;
the agent maps "quita el 3" / "el 2 son 2 kg" onto `remove` / `update`.
"""

from datetime import date

from pydantic import BaseModel, Field

from homeops.db.models import Unit
from homeops.llm.untrusted import clean
from homeops.tools.pantry import AddItemsArgs, NewItem
from homeops.vision.receipt import ReceiptParse, line_doubtful, pantry_quantity

UNIT_LABEL = {Unit.UNIT: "ud", Unit.G: "g", Unit.KG: "kg", Unit.ML: "ml", Unit.L: "l"}
ASK = "¿Lo añado a la despensa? Responde «sí», o corrige, p. ej. «quita el 3» o «el 2 son 2 kg»."


class DraftItem(BaseModel):
    # Same limits as the pantry's `NewItem`, so a draft that exists can always be saved
    name: str = Field(min_length=1, max_length=200)
    quantity: float = Field(gt=0, le=100_000)
    unit: Unit
    line_total: float | None = None
    doubtful: bool = False  # the receipt's numbers for this line disagree: ask the user


class ReceiptDraft(BaseModel):
    store: str | None
    purchase_date: date | None
    total: float | None
    lines_sum: float
    totals_match: bool | None
    items: list[DraftItem]  # food and drink: these go to the pantry
    skipped: list[str] = Field(default_factory=list)  # bags, cleaning, toiletries

    @classmethod
    def from_parse(cls, parse: ReceiptParse) -> "ReceiptDraft":
        receipt = parse.receipt
        items, skipped = [], []
        for line in receipt.lines:
            if not line.is_food:
                skipped.append(line.name)
                continue
            quantity, unit = pantry_quantity(line)
            name = clean(line.name)[:200]
            if not name or quantity > 100_000:  # misread: listed, so the user can add it by hand
                skipped.append(name or line.text.strip() or "(línea sin nombre)")
                continue
            items.append(
                DraftItem(
                    name=name,
                    quantity=quantity,
                    unit=unit,
                    line_total=line.line_total,
                    doubtful=line_doubtful(line),
                )
            )
        return cls(
            store=clean(receipt.store)[:100] or None if receipt.store else None,
            purchase_date=receipt.purchase_date,
            total=receipt.total,
            lines_sum=parse.lines_sum,
            totals_match=parse.totals_match,
            items=items,
            skipped=skipped,
        )

    # ------------------------------------------------------- corrections

    def _index(self, number: int) -> int:
        if not 1 <= number <= len(self.items):
            raise IndexError(f"no item {number}: the list has {len(self.items)}")
        return number - 1

    def remove(self, number: int) -> DraftItem:
        """Remove item `number` (1-based, as shown to the user)."""
        return self.items.pop(self._index(number))

    def update(
        self,
        number: int,
        *,
        name: str | None = None,
        quantity: float | None = None,
        unit: Unit | None = None,
    ) -> DraftItem:
        item = self.items[self._index(number)]
        changed = item.model_copy(
            update={
                k: v
                for k, v in {"name": name, "quantity": quantity, "unit": unit}.items()
                if v is not None
            }
            | {"doubtful": False}  # the user has looked at it
        )
        self.items[self._index(number)] = DraftItem.model_validate(changed.model_dump())
        return self.items[self._index(number)]

    def add(self, name: str, quantity: float, unit: Unit) -> DraftItem:
        item = DraftItem(name=name, quantity=quantity, unit=unit)
        self.items.append(item)
        return item

    # ----------------------------------------------------------- output

    def to_add_items(self) -> AddItemsArgs:
        return AddItemsArgs(
            items=[NewItem(name=i.name, quantity=i.quantity, unit=i.unit) for i in self.items],
            purchased_at=self.purchase_date,
        )

    def heading(self) -> str:
        """ "🧾 Mercadona · 19/10/2026 · 23,45 €" """
        head = " · ".join(
            part
            for part in (
                self.store,
                self.purchase_date.strftime("%d/%m/%Y") if self.purchase_date else None,
                f"{format_euros(self.total)} €" if self.total is not None else None,
            )
            if part
        )
        return f"🧾 {head}" if head else "🧾 Ticket"

    def summary(self, question: str = ASK) -> str:
        """Chat message (Spanish) listing the items and asking for confirmation."""
        rows = [self.heading(), ""]
        rows.append(f"He leído {len(self.items)} productos:")
        rows += [
            f"{n}. {item.name} — {format_amount(item.quantity)} {UNIT_LABEL[item.unit]}"
            + (" ❓" if item.doubtful else "")
            for n, item in enumerate(self.items, start=1)
        ]
        if any(item.doubtful for item in self.items):
            rows += ["", "❓ = no estoy seguro de la cantidad, revísala."]
        if self.skipped:
            rows += ["", f"No van a la despensa: {', '.join(self.skipped)}."]
        if self.totals_match is False and self.total is not None:
            rows += [
                "",
                f"⚠️ Las líneas suman {format_euros(self.lines_sum)} € pero el total es "
                f"{format_euros(self.total)} €: puede faltar o sobrar algún producto.",
            ]
        rows += ["", question]
        return "\n".join(rows)


def format_amount(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def format_euros(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")
