"""Pantry tools: add, consume, remove, list and expiring items.

Each tool takes a SQLAlchemy session, the household id and a Pydantic
arguments model. The argument models double as the JSON schemas the LLM
sees, so their docstrings and field descriptions are written for the model.
Tools only `flush()`: the caller owns the transaction (see `session_scope`).
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db.models import Household, Location, PantryItem, Purchase, Unit
from homeops.tools.expiry import Classifier, EstimateExpiryArgs, estimate_expiry
from homeops.tools.matching import matches, same_name
from homeops.units import compatible, convert

_STEP = Decimal("0.001")  # pantry_items.quantity is NUMERIC(10, 3)

# ----------------------------------------------------------------- arguments


class NewItem(BaseModel):
    name: str = Field(min_length=1, max_length=200, description="Product name, as the user said it")
    quantity: float = Field(
        gt=0, le=100_000, description="Total amount: 2 bricks of 1 l -> 2 with unit l"
    )
    unit: Unit
    location: Location | None = Field(
        default=None,
        description="Only if the user says where; leave empty and it is chosen automatically",
    )
    expires_at: date | None = Field(
        default=None,
        description="Only a date the user said (YYYY-MM-DD); leave empty and it is estimated",
    )


class AddItemsArgs(BaseModel):
    """Add bought products to the household pantry."""

    items: list[NewItem] = Field(min_length=1)
    location: Location | None = Field(
        default=None, description="Only if the user says where all the items go"
    )
    purchased_at: date | None = Field(
        default=None, description="Only if not bought today (YYYY-MM-DD)"
    )


class ConsumeItemArgs(BaseModel):
    """Mark a pantry product as used up, fully or partly (eaten, drunk, cooked with)."""

    name: str = Field(min_length=1)
    quantity: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Only when the user says an amount ('2 yogures', '200 g'). "
            "Leave empty when all of it was used ('se acabó', 'he usado el pollo')"
        ),
    )
    unit: Unit | None = Field(default=None, description="Unit of `quantity`, if not the item's")


class RemoveItemArgs(BaseModel):
    """Delete a product from the pantry without using it (thrown away or added by mistake)."""

    name: str = Field(min_length=1)


class ListPantryArgs(BaseModel):
    """List what the household has at home (fridge, freezer and cupboards)."""

    name: str | None = Field(
        default=None, description="Only items matching this product name, e.g. 'huevos'"
    )
    location: Location | None = Field(
        default=None,
        description=(
            "Only one storage place, and only when the user names it: nevera = fridge, "
            "congelador = freezer, armario = pantry. Leave empty to search the whole home"
        ),
    )


class GetExpiringArgs(BaseModel):
    """List pantry items that expire within the next `days` days, including already expired ones."""

    days: int = Field(ge=0, le=365)


# ------------------------------------------------------------------- results


class PantryItemView(BaseModel):
    id: int
    name: str
    quantity: float
    unit: Unit
    location: Location
    expires_at: date | None
    expiry_estimated: bool
    days_left: int | None = Field(description="Negative when already expired")


class AddItemsResult(BaseModel):
    status: Literal["added"] = "added"
    items: list[PantryItemView]


class ConsumeResult(BaseModel):
    status: Literal["consumed", "not_found", "ambiguous", "unit_mismatch"]
    name: str | None = Field(default=None, description="The pantry item that matched")
    consumed: float | None = None
    unit: Unit | None = None
    shortfall: float | None = Field(
        default=None, description="Asked to use more than there was; this much was missing"
    )
    remaining: list[PantryItemView] = Field(default_factory=list)
    candidates: list[str] = Field(default_factory=list, description="Names to ask the user about")


class RemoveResult(BaseModel):
    status: Literal["removed", "not_found", "ambiguous"]
    removed: list[PantryItemView] = Field(default_factory=list)
    candidates: list[str] = Field(default_factory=list, description="Names to ask the user about")


# ------------------------------------------------------------------- helpers


def household_today(session: Session, household_id: int) -> date:
    """Today's date in the household's own timezone."""
    tz = session.execute(
        select(Household.timezone).where(Household.id == household_id)
    ).scalar_one()
    return datetime.now(ZoneInfo(tz)).date()


def _view(item: PantryItem, today: date) -> PantryItemView:
    return PantryItemView(
        id=item.id,
        name=item.name,
        quantity=float(item.quantity),
        unit=item.unit,
        location=item.location,
        expires_at=item.expires_at,
        expiry_estimated=item.expiry_estimated,
        days_left=(item.expires_at - today).days if item.expires_at else None,
    )


def _items(session: Session, household_id: int) -> list[PantryItem]:
    return list(
        session.scalars(
            select(PantryItem)
            .where(PantryItem.household_id == household_id)
            .order_by(PantryItem.location, PantryItem.name, PantryItem.id)
        )
    )


def _first_to_use(item: PantryItem) -> tuple[bool, date, int]:
    # Soonest expiry first; items without a date last
    return (item.expires_at is None, item.expires_at or date.max, item.id)


@dataclass
class _Match:
    rows: list[PantryItem] = field(default_factory=list)  # one product, oldest first
    candidates: list[str] = field(default_factory=list)  # set when ambiguous


def _find(session: Session, household_id: int, query: str) -> _Match:
    """Find the pantry rows (one product, maybe several packs) the user means."""
    groups: list[list[PantryItem]] = []
    for item in _items(session, household_id):
        if not matches(query, item.name):
            continue
        group = next((g for g in groups if same_name(g[0].name, item.name)), None)
        if group is None:
            groups.append([item])
        else:
            group.append(item)

    exact = [g for g in groups if same_name(query, g[0].name)]
    if len(exact) == 1:
        groups = exact
    if len(groups) == 1:
        return _Match(rows=sorted(groups[0], key=_first_to_use))
    return _Match(candidates=sorted(g[0].name for g in groups))


def _capitalise(name: str) -> str:
    name = " ".join(name.split())
    return name[:1].upper() + name[1:]


# --------------------------------------------------------------------- tools


def add_items(
    session: Session,
    household_id: int,
    args: AddItemsArgs,
    today: date | None = None,
    *,
    classify: Classifier | None = None,
) -> AddItemsResult:
    """Add items; a pack identical to one already there (name, unit, place, expiry) is merged.

    A missing location or expiry date is filled in from the shelf-life table
    (`classify` handles names the table does not know); estimated dates are flagged.
    """
    today = today or household_today(session, household_id)
    bought = min(args.purchased_at or today, today)  # a misread future date means today
    existing = _items(session, household_id)
    touched: list[PantryItem] = []

    for new in args.items:
        location = new.location or args.location
        expires_at, estimated = new.expires_at, False
        if location is None or expires_at is None:
            guess = estimate_expiry(
                EstimateExpiryArgs(name=new.name, location=location), bought, classify=classify
            )
            location = guess.location
            if expires_at is None and guess.expires_at is not None:
                expires_at, estimated = guess.expires_at, True

        quantity = Decimal(str(new.quantity)).quantize(_STEP)
        same = next(
            (
                item
                for item in existing
                if same_name(item.name, new.name)
                and (item.unit, item.location, item.expires_at) == (new.unit, location, expires_at)
            ),
            None,
        )
        if same is not None:
            same.quantity += quantity
        else:
            same = PantryItem(
                household_id=household_id,
                name=_capitalise(new.name),
                quantity=quantity,
                unit=new.unit,
                location=location,
                purchased_at=bought,
                expires_at=expires_at,
                expiry_estimated=estimated,
            )
            session.add(same)
            existing.append(same)
        if same not in touched:
            touched.append(same)
        # kept after the pack is used up: how often it is bought (tools/stock.py)
        session.add(
            Purchase(
                household_id=household_id,
                name=_capitalise(new.name),
                quantity=quantity,
                unit=new.unit,
                bought_on=bought,
            )
        )

    session.flush()
    return AddItemsResult(items=[_view(item, today) for item in touched])


def consume_item(
    session: Session, household_id: int, args: ConsumeItemArgs, today: date | None = None
) -> ConsumeResult:
    """Use up an item, soonest-expiring pack first. Packs that reach zero are deleted."""
    today = today or household_today(session, household_id)
    match = _find(session, household_id, args.name)
    if not match.rows:
        status = "ambiguous" if match.candidates else "not_found"
        return ConsumeResult(status=status, candidates=match.candidates)

    rows = match.rows
    name = rows[0].name
    unit = args.unit or rows[0].unit
    if not all(compatible(unit, row.unit) for row in rows):
        return ConsumeResult(
            status="unit_mismatch", name=name, unit=unit, remaining=[_view(r, today) for r in rows]
        )

    available = sum((convert(r.quantity, r.unit, unit) for r in rows), Decimal(0))
    wanted = available if args.quantity is None else Decimal(str(args.quantity))

    left = wanted
    for row in rows:
        if left <= 0:
            break
        take = min(convert(row.quantity, row.unit, unit), left)
        row.quantity = (row.quantity - convert(take, unit, row.unit)).quantize(_STEP)
        left -= take
        if row.quantity <= 0:
            session.delete(row)

    session.flush()
    remaining = [r for r in rows if r.quantity > 0]
    return ConsumeResult(
        status="consumed",
        name=name,
        consumed=float(wanted - left),
        unit=unit,
        shortfall=float(left) if left > 0 else None,
        remaining=[_view(r, today) for r in remaining],
    )


def remove_item(
    session: Session, household_id: int, args: RemoveItemArgs, today: date | None = None
) -> RemoveResult:
    """Delete every pack of the matching item, and today's purchase of it: removed the day
    it was added, it was most likely added by mistake, not bought (tools/stock.py)."""
    today = today or household_today(session, household_id)
    match = _find(session, household_id, args.name)
    if not match.rows:
        status = "ambiguous" if match.candidates else "not_found"
        return RemoveResult(status=status, candidates=match.candidates)

    removed = [_view(row, today) for row in match.rows]
    for row in match.rows:
        session.delete(row)
    bought_today = session.scalars(
        select(Purchase).where(Purchase.household_id == household_id, Purchase.bought_on == today)
    )
    for purchase in bought_today:
        if same_name(purchase.name, match.rows[0].name):
            session.delete(purchase)
    session.flush()
    return RemoveResult(status="removed", removed=removed)


def list_pantry(
    session: Session, household_id: int, args: ListPantryArgs, today: date | None = None
) -> list[PantryItemView]:
    today = today or household_today(session, household_id)
    return [
        _view(item, today)
        for item in _items(session, household_id)
        if (args.location is None or item.location == args.location)
        and (args.name is None or matches(args.name, item.name))
    ]


def get_expiring(
    session: Session, household_id: int, args: GetExpiringArgs, today: date | None = None
) -> list[PantryItemView]:
    """Items expiring on or before today + `days`, soonest first (expired ones included)."""
    today = today or household_today(session, household_id)
    items = session.scalars(
        select(PantryItem)
        .where(
            PantryItem.household_id == household_id,
            PantryItem.expires_at <= today + timedelta(days=args.days),
        )
        .order_by(PantryItem.expires_at, PantryItem.name)
    )
    return [_view(item, today) for item in items]
