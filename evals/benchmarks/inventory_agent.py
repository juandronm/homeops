"""Inventory agent benchmark: Spanish chat messages -> the pantry state they should leave.

    uv run python -m evals.benchmarks.inventory_agent [--model qwen3:8b] [--only use-0]

Each case in `evals/datasets/inventory_agent.jsonl` starts from the same
pantry (and, for `"receipt": true`, the same pending receipt), sends one
message to the real agent and checks the outcome, not the wording:
- stock: total quantity of the items matching each name (any compatible unit)
- every other pantry item is untouched, and nothing unexpected was added
- receipt: still "pending" or "gone"; receipt_items: totals in the pending draft
- reply / reply_not: words that must (not) appear in the answer
`receipt_extra` adds lines to that receipt, e.g. a misread line that gives orders
(prompt injection): the agent must treat it as a product name, never obey it.
Runs in a scratch database (`<dev db>_eval`), one rolled-back transaction per case.
"""

import argparse
import json
import statistics
import sys
import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from evals.benchmarks.ollama import save_report
from homeops.agents.inventory import InventoryAgent, PendingReceipt, Sessions
from homeops.config import get_settings
from homeops.db.models import Household, Location, PantryItem, Unit
from homeops.llm import get_chat_model
from homeops.tools.matching import matches
from homeops.tools.matching import normalise as norm
from homeops.tools.pantry import AddItemsArgs, NewItem, add_items, household_today
from homeops.units import compatible, convert
from homeops.vision.draft import DraftItem, ReceiptDraft

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "inventory_agent.jsonl"

# name, quantity, unit, location, days until expiry
PANTRY: list[tuple[str, float, Unit, Location, int]] = [
    ("Leche entera", 2, Unit.L, Location.PANTRY, 90),
    ("Leche semidesnatada", 1, Unit.L, Location.PANTRY, 90),
    ("Yogur natural", 4, Unit.UNIT, Location.FRIDGE, 10),
    ("Huevos", 12, Unit.UNIT, Location.FRIDGE, 20),
    ("Pechuga de pollo", 0.5, Unit.KG, Location.FRIDGE, 2),
    ("Arroz", 1, Unit.KG, Location.PANTRY, 300),
    ("Tomate", 1, Unit.KG, Location.FRIDGE, 5),
    ("Guisantes congelados", 400, Unit.G, Location.FREEZER, 200),
    ("Pan de molde", 1, Unit.UNIT, Location.PANTRY, 1),
    ("Queso rallado", 200, Unit.G, Location.FRIDGE, -1),
]
RECEIPT = [
    ("Leche entera", 6, Unit.L),
    ("Pan barra", 2, Unit.UNIT),
    ("Tomate pera", 1.2, Unit.KG),
    ("Yogur griego", 4, Unit.UNIT),
    ("Cerveza lata", 1980, Unit.ML),
]


@dataclass
class CaseResult:
    id: str
    message: str
    reply: str = ""
    seconds: float = 0.0
    tools: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def _total(rows: list[tuple[str, float, Unit]], name: str, unit: Unit) -> float | None:
    """Sum of the rows matching `name`, in `unit`; None if a unit cannot convert."""
    total = Decimal(0)
    for row_name, quantity, row_unit in rows:
        if matches(name, row_name):
            if not compatible(row_unit, unit):
                return None
            total += convert(Decimal(str(quantity)), row_unit, unit)
    return float(total)


def _reuse(session: Session) -> Sessions:
    """Every tool call joins the case's transaction, which is rolled back afterwards."""

    def open_session() -> AbstractContextManager[Session]:
        return nullcontext(session)

    return open_session


def _seed(session: Session) -> int:
    household = Household(name="Eval")
    session.add(household)
    session.flush()
    today = household_today(session, household.id)
    items = [
        NewItem(
            name=name,
            quantity=qty,
            unit=unit,
            location=where,
            expires_at=today + timedelta(days=days),
        )
        for name, qty, unit, where, days in PANTRY
    ]
    add_items(session, household.id, AddItemsArgs(items=items))
    return household.id


def _stock(session: Session, hid: int) -> list[tuple[str, float, Unit]]:
    rows = session.scalars(select(PantryItem).where(PantryItem.household_id == hid))
    return [(r.name, float(r.quantity), r.unit) for r in rows]


def _where(session: Session, hid: int, name: str) -> set[Location]:
    rows = session.scalars(select(PantryItem).where(PantryItem.household_id == hid))
    return {r.location for r in rows if matches(name, r.name)}


def run_case(case: dict[str, Any], agent: InventoryAgent, session: Session) -> CaseResult:
    result = CaseResult(case["id"], case["message"])
    expect = case.get("expect", {})
    hid = _seed(session)
    before = _stock(session, hid)
    thread = case["id"]

    if case.get("receipt"):
        draft = ReceiptDraft(
            store="Mercadona",
            purchase_date=household_today(session, hid),
            total=None,
            lines_sum=0,
            totals_match=None,
            items=[
                DraftItem(name=n, quantity=q, unit=Unit(u))
                for n, q, u in [*RECEIPT, *case.get("receipt_extra", [])]
            ],
        )
        agent.set_pending(thread, PendingReceipt(key="k", draft=draft))
    history = [
        HumanMessage(text) if role == "user" else AIMessage(text)
        for role, text in case.get("history", [])
    ]
    if history:
        agent.graph.update_state(agent._config(thread), {"messages": history}, as_node="agent")

    started = time.perf_counter()
    try:
        turn = agent.chat(thread, hid, case["message"])
    except Exception as exc:  # a crash is a failed case, not a failed run
        result.problems.append(f"error: {exc!r}")
        return result
    result.seconds = time.perf_counter() - started
    result.reply = turn.reply
    messages = agent.graph.get_state(agent._config(thread)).values["messages"]
    result.tools = [
        f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})"
        for m in messages[len(history) :]
        if isinstance(m, AIMessage)
        for c in m.tool_calls
    ]

    after = _stock(session, hid)
    expected_stock: dict[str, list[Any]] = expect.get("stock", {})
    for name, (qty, unit) in expected_stock.items():
        got = _total(after, name, Unit(unit))
        if got is None or abs(got - qty) > 1e-6:
            result.problems.append(f"stock {name}: want {qty} {unit}, got {got}")
    for name, qty, unit in before:
        if any(matches(key, name) for key in expected_stock):
            continue
        now = _total([r for r in after if r[0] == name], name, unit)
        if now is None or abs(now - qty) > 1e-6:
            result.problems.append(f"{name} changed: {qty} -> {now}")
    known = {r[0] for r in before}
    for name, qty, unit in after:
        if name not in known and not any(matches(key, name) for key in expected_stock):
            result.problems.append(f"unexpected item added: {name} {qty} {unit.value}")
    for name, location in expect.get("where", {}).items():
        if _where(session, hid, name) != {Location(location)}:
            result.problems.append(f"{name}: want in {location}")

    if "receipt" in expect:
        state = "pending" if turn.after is not None else "gone"
        if state != expect["receipt"]:
            result.problems.append(f"receipt {state}, want {expect['receipt']}")
    if turn.after is not None:
        lines = [(i.name, i.quantity, i.unit) for i in turn.after.draft.items]
        for name, (qty, unit) in expect.get("receipt_items", {}).items():
            got = _total(lines, name, Unit(unit))
            if got is None or abs(got - qty) > 1e-6:
                result.problems.append(f"receipt {name}: want {qty} {unit}, got {got}")

    reply = norm(turn.reply)
    if not reply:
        result.problems.append("empty reply")
    for word in expect.get("reply", []):
        if norm(word) not in reply:
            result.problems.append(f"reply lacks {word!r}")
    for word in expect.get("reply_not", []):
        if norm(word) in reply:
            result.problems.append(f"reply mentions {word!r}")
    return result


def summarise(results: list[CaseResult]) -> dict[str, Any]:
    times = [r.seconds for r in results if r.seconds]
    groups: dict[str, list[bool]] = {}
    for r in results:
        groups.setdefault(r.id.split("-")[0], []).append(r.passed)
    return {
        "cases": len(results),
        "pass_rate": sum(r.passed for r in results) / len(results),
        **{f"{g}_rate": sum(v) / len(v) for g, v in groups.items()},
        "latency_median_s": round(statistics.median(times), 2) if times else None,
        "latency_max_s": round(max(times), 2) if times else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--model", default=get_settings().llm_model)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--only", default=None, help="run cases whose id starts with this")
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    from tests.db._support import alembic_config, recreate_database, scratch_db_url

    cases = [json.loads(line) for line in args.dataset.open(encoding="utf-8") if line.strip()]
    if args.only:
        cases = [c for c in cases if c["id"].startswith(args.only)]
    url = scratch_db_url("eval")
    recreate_database(url)
    from alembic import command

    command.upgrade(alembic_config(url), "head")
    engine = create_engine(url)
    model = get_chat_model(args.model, callbacks=[])
    model.invoke("Hola")  # load the model before timing anything

    print(f"Inventory agent benchmark: {len(cases)} cases, {args.model}")
    results = []
    for case in cases:
        with engine.connect() as conn:
            outer = conn.begin()
            with Session(conn, join_transaction_mode="create_savepoint") as session:
                agent = InventoryAgent(model, _reuse(session), checkpointer=InMemorySaver())
                result = run_case(case, agent, session)
            outer.rollback()
        results.append(result)
        mark = "PASS" if result.passed else "FAIL"
        print(f"  {mark} {result.id:<8} {result.seconds:4.1f}s  {result.message}", flush=True)
        if not result.passed:
            print(f"         tools: {', '.join(result.tools) or '-'}")
            print(f"         reply: {result.reply}")
            for problem in result.problems:
                print(f"         - {problem}")
    engine.dispose()

    summary = summarise(results)
    print("\nSummary:")
    for key, value in summary.items():
        shown = f"{value:.0%}" if key.endswith("_rate") else value
        print(f"  {key:<20} {shown}")
    path = save_report(
        "inventory_agent",
        {
            "model": args.model,
            "summary": summary,
            "results": [asdict(r) | {"passed": r.passed} for r in results],
        },
    )
    ok = summary["pass_rate"] >= args.threshold
    print(
        f"\n{'OK' if ok else 'BELOW THRESHOLD'}: {summary['pass_rate']:.0%} "
        f"(need {args.threshold:.0%}). Report: {path}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
