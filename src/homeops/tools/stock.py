"""Low stock: the staples a household buys on a rhythm, now gone or nearly.

Learned from purchases (`purchases`, written by `add_items`), not from what the family
says they ate: receipts are what they reliably send. Plain code, no model.
"""

from datetime import date, timedelta
from decimal import Decimal
from itertools import pairwise
from statistics import median

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from homeops.db.models import PantryItem, Purchase, Unit
from homeops.tools.matching import same_name
from homeops.tools.pantry import household_today
from homeops.units import compatible, convert

WINDOW_DAYS = 60  # purchases older than this say little about the current rhythm
MIN_BUYS = 3  # bought on this many different days to count as a staple
LOW_SHARE = Decimal("0.25")  # under a quarter of a usual buy counts as nearly gone


class LowStockItem(BaseModel):
    name: str
    every_days: int  # the usual gap between buys
    left: float  # in `unit`
    unit: Unit


def low_stock(session: Session, household_id: int, today: date | None = None) -> list[LowStockItem]:
    """Staples whose usual gap since the last buy has passed and that are (nearly) gone.

    One is reminded for up to twice its gap; after that the family has stopped buying it.
    shortcut: names are grouped with `same_name`, so «leche» said in chat and «Leche entera»
    from a receipt are two items; group by the shelf-life category if that splits staples.
    """
    today = today or household_today(session, household_id)
    rows = session.scalars(
        select(Purchase)
        .where(
            Purchase.household_id == household_id,
            Purchase.bought_on > today - timedelta(days=WINDOW_DAYS),
        )
        .order_by(Purchase.bought_on)
    )
    groups: list[list[Purchase]] = []
    for row in rows:
        group = next(
            (
                g
                for g in groups
                if same_name(g[0].name, row.name) and compatible(g[0].unit, row.unit)
            ),
            None,
        )
        if group is None:
            groups.append([row])
        else:
            group.append(row)
    pantry = list(
        session.scalars(select(PantryItem).where(PantryItem.household_id == household_id))
    )

    found = []
    for group in groups:
        latest = group[-1]
        unit = latest.unit
        by_day: dict[date, Decimal] = {}
        for p in group:  # two lines of milk on one receipt are one buy
            by_day[p.bought_on] = by_day.get(p.bought_on, Decimal(0)) + convert(
                p.quantity, p.unit, unit
            )
        days = sorted(by_day)
        if len(days) < MIN_BUYS:
            continue
        every = round(median((b - a).days for a, b in pairwise(days)))
        if not every <= (today - days[-1]).days <= 2 * every:
            continue
        left = sum(
            (
                convert(i.quantity, i.unit, unit)
                for i in pantry
                if same_name(i.name, latest.name) and compatible(i.unit, unit)
            ),
            Decimal(0),
        )
        if left <= median(by_day.values()) * LOW_SHARE:
            found.append(
                LowStockItem(name=latest.name, every_days=every, left=float(left), unit=unit)
            )
    return found
