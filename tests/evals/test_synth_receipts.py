import json
import random
from pathlib import Path

import pytest

from evals.synth_receipts import FONT_DIRS, FONTS, generate, make_receipt, render_text


def test_receipt_totals_add_up() -> None:
    rng = random.Random(1)
    for i, layout in enumerate(["mercadona", "lidl", "dia"] * 3):
        receipt = make_receipt(i, rng, layout, photo=False)
        assert receipt.total == round(sum(line.line_total for line in receipt.lines), 2)
        for line in receipt.lines:
            if line.weight_kg is not None:
                assert line.line_total == round(line.weight_kg * line.unit_price, 2)
            else:
                assert line.line_total == round(line.count * line.unit_price, 2)


@pytest.mark.parametrize("layout", ["mercadona", "lidl", "dia"])
def test_every_line_and_the_total_are_printed(layout: str) -> None:
    receipt = make_receipt(1, random.Random(3), layout, photo=False)
    text = "\n".join(row for row, _ in render_text(receipt)).lower()

    for line in receipt.lines:
        assert line.printed.lower() in text
    assert f"{receipt.total:.2f}".replace(".", ",") in text
    assert "sintetico" in text


@pytest.mark.skipif(
    not any((d / FONTS["regular"][i]).exists() for d in FONT_DIRS for i in range(2)),
    reason="no monospace font installed",
)
def test_generate_writes_images_and_labels(tmp_path: Path) -> None:
    receipts = generate(count=2, seed=1, out_dir=tmp_path)

    text = (tmp_path / "labels.jsonl").read_text("utf-8")
    labels = [json.loads(line) for line in text.splitlines()]
    assert [label["id"] for label in labels] == [r.id for r in receipts] == ["r01", "r02"]
    assert all((tmp_path / label["file"]).stat().st_size > 10_000 for label in labels)
    assert [label["photo"] for label in labels] == [False, True]
