from evals.benchmarks.receipts import score, summarise
from homeops.vision.receipt import ParsedReceipt, ReceiptLine, ReceiptParse

LABEL = {
    "id": "r01",
    "layout": "mercadona",
    "photo": False,
    "store": "Mercadona",
    "when": "2026-10-19T10:03",
    "total": 2.55,
    "lines": [
        {
            "printed": "PAN BARRA",
            "match": r"\bpan\b",
            "food": True,
            "line_total": 1.3,
            "accept": [[2, "unit"]],
        },
        {
            "printed": "LECHE SEMI. 1L",
            "match": "leche",
            "food": True,
            "line_total": 1.25,
            "accept": [[1, "l"]],
        },
    ],
}


def test_recall_and_precision_count_missed_and_invented_lines() -> None:
    # The model reads the bread right, misses the milk and invents a bag
    parse = ReceiptParse(
        receipt=ParsedReceipt(
            store="MERCADONA",
            date_text="19/10/2026 10:03",
            total=2.55,
            lines=[
                ReceiptLine(
                    text="PAN BARRA",
                    name="Pan",
                    count=2,
                    unit_price=0.65,
                    line_total=1.3,
                    is_food=True,
                ),
                ReceiptLine(text="BOLSA", name="Bolsa", line_total=0.15, is_food=False),
            ],
        ),
        source="vision",
        lines_sum=1.45,
        totals_match=False,
        seconds=1.0,
    )

    result = score(LABEL, parse)
    summary = summarise([result])

    assert [ln.found for ln in result.lines] == [True, False]
    assert result.extra_lines == ["BOLSA"]
    assert summary["item_recall"] == 0.5  # 1 of 2 printed lines found
    assert summary["item_precision"] == 0.5  # 1 of 2 returned lines is printed
    assert summary["quantity_rate"] == 0.5
    assert summary["price_rate"] == 0.5
    assert summary["total_rate"] == 1
    assert summary["perfect_receipt_rate"] == 0
