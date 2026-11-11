import json
import os
from pathlib import Path
from typing import Any

import pytest

from evals import run_evals


def test_latest_summary_reads_only_reports_from_this_run(tmp_path: Path) -> None:
    old = tmp_path / "routing-20261101-100000.json"
    old.write_text(json.dumps({"summary": {"pass_rate": 0.5}}), "utf-8")
    os.utime(old, (1000, 1000))
    new = tmp_path / "routing-20261111-100000.json"
    new.write_text(json.dumps({"summary": {"pass_rate": 0.97}}), "utf-8")

    assert run_evals.latest_summary("routing", 2000, tmp_path) == {"pass_rate": 0.97}
    assert run_evals.latest_summary("receipts", 0, tmp_path) == {}


def test_a_crashing_benchmark_is_a_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(name: str) -> Any:
        raise RuntimeError("Ollama is down")

    monkeypatch.setattr("importlib.import_module", boom)

    passed, summary, _ = run_evals.run("routing")

    assert not passed
    assert summary == {}  # it saved no report


def test_one_fail_fails_the_run_and_skip_leaves_it_out(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(name: str) -> tuple[bool, dict[str, Any], float]:
        return name != "receipts", {"pass_rate": 1.0}, 1.0

    monkeypatch.setattr(run_evals, "run", fake_run)

    assert run_evals.main([]) == 1
    assert run_evals.main(["--skip", "receipts"]) == 0
    with pytest.raises(SystemExit):
        run_evals.main(["--skip", "nope"])


def test_shown_formats_rates_and_the_judge_score() -> None:
    assert run_evals.shown("pass_rate", 0.97) == "97.0%"
    assert run_evals.shown("judge_score_mean", 1.0) == "1.0"
    assert run_evals.shown("item_recall", None) == "-"
