"""Finance agent benchmark: Spanish budget messages -> the tool and the budgets they leave.

    uv run python -m evals.benchmarks.finance_agent [--model qwen3:8b] [--only set-]

Each case in `evals/datasets/finance_agent.jsonl` starts from a household with
a 400 € budget for this month, sends one message to the real agent and checks:
- tool: the tool it must have called (set_budget, get_budget_status, get_monthly_report)
- budgets: every budget row afterwards, as [month or null for this month, category
  or null for the whole month, amount]; left out = still only the 400 € one,
  so «100 € para limpieza» or a budget with no amount must save nothing
- the reply is not empty (code writes it, so its wording is not checked)
Runs in a scratch database (`<dev db>_eval`), one rolled-back transaction per case.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from evals.benchmarks.inventory_agent import CaseResult, _reuse, summarise
from evals.benchmarks.ollama import save_report
from homeops.agents.finance import FinanceAgent
from homeops.agents.inventory import Context
from homeops.config import get_settings
from homeops.db.models import Budget, Household
from homeops.llm import get_chat_model
from homeops.tools.finance import SetBudgetArgs, _month_start, set_budget
from homeops.tools.pantry import household_today

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "finance_agent.jsonl"
START_BUDGET = [[None, None, 400]]


def _budgets(session: Session, hid: int) -> set[tuple[str, str | None, float]]:
    rows = session.scalars(select(Budget).where(Budget.household_id == hid))
    return {(r.month.isoformat(), r.category, float(r.amount)) for r in rows}


def run_case(case: dict[str, Any], agent: FinanceAgent, session: Session) -> CaseResult:
    result = CaseResult(case["id"], case["message"])
    expect = case.get("expect", {})
    household = Household(name="Eval")
    session.add(household)
    session.flush()
    hid = household.id
    set_budget(session, hid, SetBudgetArgs(amount=400))
    today = household_today(session, hid)

    messages: list[AnyMessage] = [
        HumanMessage(text) if role == "user" else AIMessage(text)
        for role, text in case.get("history", [])
    ]
    messages.append(HumanMessage(case["message"]))
    started = time.perf_counter()
    try:
        state = agent.graph.invoke(
            {"messages": messages},
            RunnableConfig(recursion_limit=agent.recursion_limit),
            context=Context(hid),
        )
    except Exception as exc:  # a crash is a failed case, not a failed run
        result.problems.append(f"error: {exc!r}")
        return result
    result.seconds = time.perf_counter() - started
    new = state["messages"][len(messages) :]
    calls = [c for m in new if isinstance(m, AIMessage) for c in m.tool_calls]
    result.tools = [f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})" for c in calls]
    last = new[-1] if new else None
    result.reply = last.text if isinstance(last, AIMessage) and not last.tool_calls else ""

    if expect.get("tool") and expect["tool"] not in {c["name"] for c in calls}:
        result.problems.append(f"want a {expect['tool']} call")
    want = {
        (_month_start(today, month).isoformat(), category, float(amount))
        for month, category, amount in expect.get("budgets", START_BUDGET)
    }
    got = _budgets(session, hid)
    if got != want:
        # key=str: a whole-month row's category is None, which cannot be compared with a name
        result.problems.append(f"budgets: want {sorted(want, key=str)}, got {sorted(got, key=str)}")
    if not result.reply.strip():
        result.problems.append("empty reply")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--model", default=get_settings().llm_model)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--only", default=None, help="run cases whose id starts with this")
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    from alembic import command

    from tests.db._support import alembic_config, recreate_database, scratch_db_url

    cases = [json.loads(line) for line in args.dataset.open(encoding="utf-8") if line.strip()]
    if args.only:
        cases = [c for c in cases if c["id"].startswith(args.only)]
    url = scratch_db_url("eval")
    recreate_database(url)
    command.upgrade(alembic_config(url), "head")
    engine = create_engine(url)
    model = get_chat_model(args.model, callbacks=[])
    model.invoke("Hola")  # load the model before timing anything

    print(f"Finance agent benchmark: {len(cases)} cases, {args.model}")
    results = []
    for case in cases:
        with engine.connect() as conn:
            outer = conn.begin()
            with Session(conn, join_transaction_mode="create_savepoint") as session:
                result = run_case(case, FinanceAgent(model, _reuse(session)), session)
            outer.rollback()
        results.append(result)
        mark = "PASS" if result.passed else "FAIL"
        print(f"  {mark} {result.id:<10} {result.seconds:4.1f}s  {result.message}", flush=True)
        if not result.passed:
            print(f"         tools: {', '.join(result.tools) or '-'}")
            print(f"         reply: {result.reply}")
            for problem in result.problems:
                print(f"         - {problem}")
    engine.dispose()

    summary = summarise(results)
    print("\nSummary:")
    for key, value in summary.items():
        print(f"  {key:<20} {f'{value:.0%}' if key.endswith('_rate') else value}")
    path = save_report(
        "finance_agent",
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
