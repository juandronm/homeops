from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from scripts.seed_demo import receipt_for, seed
from sqlalchemy.orm import Session

from evals.synth_receipts import render_text
from homeops.bot.households import household_for
from homeops.tools.finance import budget_status
from homeops.tools.pantry import GetExpiringArgs, get_expiring

pytestmark = pytest.mark.db

USER = 4242


def test_the_demo_household_is_the_bots_and_has_something_to_show(session: Session) -> None:
    today = datetime.now(ZoneInfo("Europe/Madrid")).date()  # the household's own today
    hid = seed(session, today, USER)

    # The allowed user's first message lands in the demo household, as Ana
    assert household_for(session, user_id=USER, chat_id=USER, name="x") == (hid, "Ana")
    expiring = get_expiring(session, hid, GetExpiringArgs(days=4), today)
    assert len(expiring) == 5
    status = budget_status(session, hid, today)
    assert status.budget == 300
    assert status.spent == 290  # any cart over 10 € goes over: warning + cheaper alternative
    assert status.category_budgets == {"Carne y pescado": 60}


def test_the_demo_receipt_is_printed_on_the_day_it_is_made() -> None:
    when = datetime(2026, 11, 16, 10, 30)
    rows = [text for text, _ in render_text(receipt_for(when))]
    assert any(row.startswith("16/11/2026 10:30") for row in rows)
    assert receipt_for(when).lines == receipt_for(datetime(2027, 1, 1)).lines  # same every run
