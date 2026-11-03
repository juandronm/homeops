"""The monthly spending report: a text for the chat and a bar chart image.

Code writes both from `budget_status`; no model is involved. The chart is drawn
with Pillow (already a dependency for receipts), one bar per spending category.
"""

import io
from datetime import date, timedelta

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from homeops.db.models import Expense
from homeops.tools.finance import MONTHS, BudgetStatus, budget_status, category_rows, in_month_of
from homeops.tools.pantry import household_today
from homeops.vision.draft import format_euros


class GetMonthlyReportArgs(BaseModel):
    """A month's spending report: total, receipts, per category, against the month before."""

    month: int | None = Field(
        default=None, ge=1, le=12, description="1-12, only if the user named a month"
    )


class MonthlyReport(BaseModel):
    status: BudgetStatus
    receipts: int
    previous: float = Field(description="Spent the month before")
    so_far: bool = Field(description="The month is not over yet")


def report_month(today: date, month: int | None) -> date:
    """A month named for a report is the latest one with that name (October, in November)."""
    if month is None:
        return today.replace(day=1)
    return date(today.year - (month > today.month), month, 1)


def monthly_report(session: Session, household_id: int, month: int | None = None) -> MonthlyReport:
    today = household_today(session, household_id)
    start = report_month(today, month)
    before = (start - timedelta(days=1)).replace(day=1)
    receipts = session.scalar(
        select(func.count()).select_from(Expense).where(*in_month_of(household_id, start))
    )
    return MonthlyReport(
        status=budget_status(session, household_id, today, start),
        receipts=receipts or 0,
        previous=budget_status(session, household_id, today, before).spent,
        so_far=start == today.replace(day=1),
    )


def _title(r: MonthlyReport) -> str:
    month = r.status.month
    return f"{MONTHS[month.month - 1]} de {month.year}" + (" (hasta hoy)" if r.so_far else "")


def format_report(r: MonthlyReport) -> str:
    s = r.status
    head = f"📊 Informe de {_title(r)}"
    if not r.receipts:
        return f"{head}: no hay tickets guardados."
    lines = [head, f"Gastado: {format_euros(s.spent)} € en {r.receipts} tickets."]
    if s.budget is not None and s.remaining is not None:
        if s.remaining < 0:
            lines.append(
                f"⚠️ Presupuesto: {format_euros(s.budget)} €, {format_euros(-s.remaining)} € de más."
            )
        else:
            left = "te quedan" if r.so_far else "te sobraron"
            lines.append(
                f"Presupuesto: {format_euros(s.budget)} €, {left} {format_euros(s.remaining)} €."
            )
    before = MONTHS[(s.month.month - 2) % 12]
    change = s.spent - r.previous
    if r.previous:
        more = "más" if change >= 0 else "menos"
        lines.append(
            f"En {before}: {format_euros(r.previous)} € ({format_euros(abs(change))} € {more})."
        )
    lines.append("")
    for name, spent, budget in category_rows(s):
        share = round(spent / s.spent * 100) if s.spent else 0
        line = f"• {name}: {format_euros(spent)} € ({share} %)"
        if budget is not None:
            line += f", de {format_euros(budget)} €" + (" ⚠️" if spent > budget else "")
        lines.append(line)
    return "\n".join(lines)


WIDTH, ROW, LABELS, TOP = 900, 52, 300, 90
# Pillow's own font has no € or accents.
# shortcut: a machine with none of these fonts falls back to it; bundle a .ttf if one shows up.
FONTS = ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")
BAR, OVER, INK = "#4a7fb5", "#d9534f", "#222222"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def report_chart(r: MonthlyReport) -> bytes | None:
    """A PNG with one bar per category (red when over its budget, a tick at the budget)."""
    rows = category_rows(r.status)
    if not r.receipts or not rows:
        return None
    font = _font(22)
    image = Image.new("RGB", (WIDTH, TOP + ROW * len(rows) + 20), "white")
    draw = ImageDraw.Draw(image)
    title = f"Gastos de {_title(r)}: {format_euros(r.status.spent)} €"
    draw.text((24, 28), title, font=_font(30), fill=INK)
    biggest = max(max(spent, budget or 0) for _, spent, budget in rows) or 1
    room = WIDTH - LABELS - 170  # space for the euros after the longest bar
    for i, (name, spent, budget) in enumerate(rows):
        y = TOP + i * ROW
        draw.text((24, y + 10), name, font=font, fill=INK)
        end = LABELS + max(2, round(spent / biggest * room))
        over = budget is not None and spent > budget
        draw.rectangle((LABELS, y + 6, end, y + ROW - 10), fill=OVER if over else BAR)
        if budget is not None:
            tick = LABELS + round(budget / biggest * room)
            draw.line((tick, y, tick, y + ROW - 4), fill=INK, width=3)
            end = max(end, tick)  # the euros go after the tick, not over it
        draw.text((end + 10, y + 10), f"{format_euros(spent)} €", font=font, fill=INK)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()
