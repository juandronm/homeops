"""A demo household in its own database, so the demo never touches the family's data.

    uv run python -m scripts.seed_demo        # (re)creates `<dev db>_demo` and fills it

Run it with your normal DATABASE_URL: it builds the `_demo` database next to it, from
the migrations, every time (running it again resets the demo). Then start the bot on
that database with the invented two-store prices, as the script prints at the end.

The household: three members with allergies, a pantry where five things expire in the
next 4 days, a 300 € budget for this month that is already almost spent (so the first
cart gets the over-budget warning and a cheaper alternative), and last month's receipts
for the report. It is linked to the first TELEGRAM_ALLOWED_USERS id, so the bot finds it.

It also writes `demo_receipt.jpg` (git-ignored): a synthetic Mercadona receipt dated today,
to send to the bot. An old real receipt works too, but its items count from the printed
date, so they show up as long expired.
"""

import dataclasses
import random
import sys
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from evals.synth_receipts import Receipt, draw, make_receipt, render_text
from homeops.config import get_settings
from homeops.db.models import Expense, Household, Location, Member, Unit
from homeops.tools.finance import SetBudgetArgs, set_budget
from homeops.tools.pantry import AddItemsArgs, NewItem, add_items

NAME = "Demo"
RECEIPT = Path("demo_receipt.jpg")

# (name, quantity, unit, where, days until it expires)
PANTRY: list[tuple[str, float, Unit, Location, int]] = [
    ("Pechuga de pollo", 500, Unit.G, Location.FRIDGE, 1),
    ("Espinacas frescas", 300, Unit.G, Location.FRIDGE, 2),
    ("Yogur natural", 4, Unit.UNIT, Location.FRIDGE, 2),
    ("Tomate pera", 1, Unit.KG, Location.FRIDGE, 3),
    ("Calabacín", 2, Unit.UNIT, Location.FRIDGE, 4),
    ("Huevos", 6, Unit.UNIT, Location.FRIDGE, 14),
    ("Leche entera", 3, Unit.L, Location.PANTRY, 60),
    ("Merluza congelada", 400, Unit.G, Location.FREEZER, 90),
    ("Arroz redondo", 1, Unit.KG, Location.PANTRY, 300),
    ("Lentejas pardinas", 500, Unit.G, Location.PANTRY, 300),
    ("Aceite de oliva", 1, Unit.L, Location.PANTRY, 365),
]

# (day of the month, store, {spending category: euros}); this month's add up to 290 €
THIS_MONTH: list[tuple[int, str, dict[str, str]]] = [
    (2, "Mercadona", {"Carne y pescado": "38.40", "Fruta y verdura": "21.15", "Despensa": "30.45"}),
    (6, "Dia", {"Lácteos y huevos": "18.60", "Pan y bollería": "6.90", "Bebidas": "14.50"}),
    (9, "Mercadona", {"Carne y pescado": "24.80", "Congelados y preparados": "19.70",
                      "Despensa": "22.30", "Otros": "8.20"}),
    (12, "Mercadona", {"Fruta y verdura": "37.35", "Lácteos y huevos": "16.25",
                       "Bebidas": "11.80", "Pan y bollería": "19.60"}),
]  # fmt: skip
LAST_MONTH: list[tuple[int, str, dict[str, str]]] = [
    (4, "Mercadona", {"Carne y pescado": "41.20", "Fruta y verdura": "25.30", "Despensa": "28.90"}),
    (11, "Dia", {"Lácteos y huevos": "21.40", "Bebidas": "16.10", "Otros": "9.75"}),
    (18, "Mercadona", {"Carne y pescado": "35.60", "Fruta y verdura": "22.85",
                       "Pan y bollería": "12.40", "Despensa": "19.95"}),
    (26, "Mercadona", {"Congelados y preparados": "24.30", "Lácteos y huevos": "18.75",
                       "Fruta y verdura": "17.20", "Bebidas": "12.60"}),
]  # fmt: skip


def _expenses(
    hid: int, month: date, rows: list[tuple[int, str, dict[str, str]]], today: date
) -> Iterator[Expense]:
    for day, store, parts in rows:
        # Early in the month the later receipts land today, never in the future
        spent_on = min(month.replace(day=day), today)
        yield Expense(
            household_id=hid,
            amount=sum((Decimal(v) for v in parts.values()), Decimal(0)),
            store=store,
            spent_on=spent_on,
            by_category=parts,
        )


def receipt_for(when: datetime) -> Receipt:
    """The same clean Mercadona receipt every run, printed at `when`."""
    receipt = make_receipt(1, random.Random(7), "mercadona", photo=False)
    return dataclasses.replace(receipt, when=when.isoformat(timespec="minutes"))


def seed(session: Session, today: date, telegram_user: int | None) -> int:
    """Fill an empty database with the demo household; returns its id."""
    # A private chat's id is the user's id, so the reminders go to that chat
    home = Household(name=NAME, telegram_chat_id=telegram_user)
    session.add(home)
    session.flush()
    session.add_all(
        [
            Member(household_id=home.id, name="Ana", telegram_user_id=telegram_user),
            Member(household_id=home.id, name="Javier", allergies=["marisco"]),
            Member(
                household_id=home.id, name="Lucas", allergies=["frutos secos"], dislikes=["brócoli"]
            ),
        ]
    )
    items = [
        NewItem(name=n, quantity=q, unit=u, location=where, expires_at=today + timedelta(days=d))
        for n, q, u, where, d in PANTRY
    ]
    add_items(session, home.id, AddItemsArgs(items=items, purchased_at=today), today)

    month = today.replace(day=1)
    last_month = (month - timedelta(days=1)).replace(day=1)
    session.add_all(_expenses(home.id, month, THIS_MONTH, today))
    session.add_all(_expenses(home.id, last_month, LAST_MONTH, today))
    set_budget(session, home.id, SetBudgetArgs(amount=300))
    set_budget(session, home.id, SetBudgetArgs(amount=60, category="Carne y pescado"))
    session.flush()
    return home.id


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    from alembic import command

    from tests.db._support import alembic_config, recreate_database, scratch_db_url

    settings = get_settings()
    url = scratch_db_url("demo")
    if url.database and url.database.endswith("_demo_demo"):
        print(
            "Run it with your normal DATABASE_URL, not the demo one: it builds the demo next to it."
        )
        return 1
    users = settings.telegram_allowed_users
    print(f"Recreating {url.database} ...")
    recreate_database(url)
    command.upgrade(alembic_config(url), "head")
    engine = create_engine(url)
    now = datetime.now(ZoneInfo("Europe/Madrid"))
    with Session(engine) as session, session.begin():
        seed(session, now.date(), users[0] if users else None)
    engine.dispose()
    draw(render_text(receipt_for(now - timedelta(hours=1)))).save(RECEIPT, quality=88)

    demo_url = url.render_as_string(hide_password=False)
    print("Demo household ready. Start the bot on it (PowerShell):\n")
    print(f'  $env:DATABASE_URL="{demo_url}"; $env:PRICE_PROVIDER="mock"')
    print("  uv run python -m homeops.bot")
    print(f"\nSend {RECEIPT.resolve()} as a photo: a receipt dated today.")
    print("Then try: «¿qué caduca esta semana?», «planifica la semana», «prepara la compra»,")
    print("«¿cómo voy de presupuesto?», /informe. Close the terminal to go back to your own data.")
    if not users:
        print("\nTELEGRAM_ALLOWED_USERS is empty: the household is not linked to any chat.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
