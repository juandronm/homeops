from evals.benchmarks.product_matching import acceptable, load_cases


def test_dataset_cases_are_unique_and_labelled() -> None:
    cases = load_cases()

    assert len(cases) >= 30
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert case.get("none") or case["want"], case["id"]


def test_a_pick_needs_every_wanted_word_and_no_avoided_one() -> None:
    case = {"want": ["leche", "entera"], "avoid": ["lactosa"]}

    assert acceptable(case, "Leche entera Hacendado")
    assert not acceptable(case, "Leche entera sin lactosa Hacendado")
    assert not acceptable(case, "Leche semidesnatada Hacendado")
    assert not acceptable(case, None)
    assert acceptable({"none": True, "want": [], "avoid": []}, None)
