"""Try the receipt -> pantry flow by hand, before the Telegram bot exists.

    uv run python scripts/demo_receipt.py evals/datasets/receipts/r01.jpg
    uv run python scripts/demo_receipt.py <photo> --save     # also add it to the pantry
    uv run python scripts/demo_receipt.py --reset            # empty the demo pantry

Prints the message the bot will send. With --save, adds the items to a
"Demo" household in the dev database (visible in VS Code's PostgreSQL view)
and shows the pantry and what expires in the next 7 days.
"""

import argparse
import sys
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from homeops.db import Household, PantryItem, session_scope
from homeops.tools.expiry import llm_classifier
from homeops.tools.pantry import (
    GetExpiringArgs,
    ListPantryArgs,
    PantryItemView,
    add_items,
    get_expiring,
    list_pantry,
)
from homeops.vision.draft import ReceiptDraft
from homeops.vision.receipt import parse_receipt

DEMO = "Demo"


def demo_household(session: Session) -> int:
    household = session.scalars(select(Household).where(Household.name == DEMO)).first()
    if household is None:
        household = Household(name=DEMO)
        session.add(household)
        session.flush()
    return household.id


def show(title: str, items: list[PantryItemView]) -> None:
    print(f"\n{title}")
    if not items:
        print("  (nothing)")
    for i in items:
        expiry = "no date" if i.expires_at is None else f"{i.expires_at} ({i.days_left} days)"
        guess = " estimated" if i.expiry_estimated else ""
        amount = f"{i.quantity:>8g} {i.unit.value:<4}"
        print(f"  {i.name:<30} {amount} {i.location.value:<8} {expiry}{guess}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("photo", type=Path, nargs="?")
    parser.add_argument("--save", action="store_true", help="add the items to the demo pantry")
    parser.add_argument("--reset", action="store_true", help="empty the demo pantry first")
    args = parser.parse_args(argv)

    if args.reset:
        with session_scope() as session:
            hid = demo_household(session)
            session.execute(delete(PantryItem).where(PantryItem.household_id == hid))
        print("Demo pantry emptied.")
    if args.photo is None:
        return 0

    print(f"Reading {args.photo} with the vision model (about 20-30 s)...")
    result = parse_receipt(args.photo.read_bytes())
    draft = ReceiptDraft.from_parse(result)
    print(f"Done in {result.seconds:.0f} s. The bot would send:\n")
    print(draft.summary())

    if not args.save:
        print("\n(Run again with --save to add these items to the demo pantry.)")
        return 0

    with session_scope() as session:
        hid = demo_household(session)
        add_items(session, hid, draft.to_add_items(), classify=llm_classifier())
        show("Demo pantry now:", list_pantry(session, hid, ListPantryArgs()))
        show("Expiring in the next 7 days:", get_expiring(session, hid, GetExpiringArgs(days=7)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
