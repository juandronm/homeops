from decimal import Decimal

from homeops.db.models import Unit
from homeops.optimisation.cart import Offer, Offers, find_offers, optimise, savings
from homeops.providers import MockPriceProvider
from homeops.providers.base import StoreProduct
from tests.fake_llm import ScriptedModel


def offer(store: str, item: str, name: str, price: str) -> Offer:
    product = StoreProduct(
        store, f"{store}-{item}", name, None, Decimal(price), Decimal(1), Unit.UNIT
    )
    return Offer(item, product)


def shelves(*offers: Offer) -> Offers:
    found: Offers = {}
    for o in offers:
        found.setdefault(o.product.store, {})[o.item] = o
    return found


# Each store is cheaper on something: a = leche, b = arroz
OFFERS = shelves(
    offer("a", "leche", "Leche entera", "0.90"),
    offer("a", "arroz", "Arroz redondo", "1.50"),
    offer("b", "leche", "Leche entera", "1.00"),
    offer("b", "arroz", "Arroz redondo", "1.20"),
)
ITEMS = ["leche", "arroz"]


def test_split_buys_each_item_where_it_is_cheapest() -> None:
    cart, single = optimise(ITEMS, OFFERS)

    assert [(line.item, line.product.store) for line in cart.lines] == [
        ("leche", "a"),
        ("arroz", "b"),
    ]
    assert (cart.total, cart.stores) == (Decimal("2.10"), ("a", "b"))
    assert (single.total, single.stores) == (Decimal("2.20"), ("b",))
    assert savings(cart, single) == Decimal("0.10")


def test_one_store_when_asked_or_when_splitting_saves_nothing() -> None:
    cart, single = optimise(ITEMS, OFFERS, max_stores=1)
    assert cart == single and cart.stores == ("b",)

    same = shelves(*(offer(s, i, i, "1.00") for s in ("a", "b") for i in ITEMS))
    cart, _ = optimise(ITEMS, same)
    assert len(cart.stores) == 1  # a tie goes to fewer stores


def test_a_store_that_lacks_an_item_loses_to_one_that_has_it() -> None:
    offers = shelves(
        offer("a", "leche", "Leche entera", "0.50"),  # cheap, but no arroz
        offer("b", "leche", "Leche entera", "1.00"),
        offer("b", "arroz", "Arroz redondo", "1.20"),
    )

    _, single = optimise(ITEMS, offers)
    cart, _ = optimise(ITEMS, offers)

    assert (single.stores, single.missing) == (("b",), ())
    assert (cart.stores, cart.total) == (("a", "b"), Decimal("1.70"))
    nothing_sold = shelves(offer("a", "leche", "Leche entera", "0.50"))
    partial, _ = optimise(ITEMS, nothing_sold)
    assert partial.missing == ("arroz",)
    assert savings(cart, partial) is None  # different items: no fair comparison


def test_a_smaller_pack_is_not_cheaper_oil() -> None:
    jug = StoreProduct("a", "1", "Aceite de oliva", None, Decimal("16.75"), Decimal(5000), Unit.ML)
    bottle = StoreProduct(
        "b", "2", "Aceite de oliva", None, Decimal("3.80"), Decimal(1000), Unit.ML
    )
    rice_a = StoreProduct("a", "3", "Arroz", None, Decimal("1.50"), Decimal(1000), Unit.G)
    rice_b = StoreProduct("b", "4", "Arroz", None, Decimal("1.20"), Decimal(1000), Unit.G)
    offers = shelves(
        Offer("aceite", jug),
        Offer("aceite", bottle),
        Offer("arroz", rice_a),
        Offer("arroz", rice_b),
    )

    cart, single = optimise(["aceite", "arroz"], offers)

    # 3,35 €/l beats 3,80 €/l; the rice is cheaper at b
    assert [(line.item, line.product.store) for line in cart.lines] == [
        ("aceite", "a"),
        ("arroz", "b"),
    ]
    assert single.stores == ("a",)
    assert savings(cart, single) == Decimal("0.30")  # only the rice: no fake 12,95 € on oil

    # Bought at b alone, the same 5 l would cost 19 €: saving counted on equal amounts
    only_b = shelves(Offer("aceite", jug), Offer("aceite", bottle))
    assert savings(*optimise(["aceite"], only_b)) == 0


def test_per_kg_and_per_piece_compare_by_the_pack() -> None:
    bag = StoreProduct(
        "a", "1", "Lechuga", None, Decimal("0.90"), Decimal(500), Unit.G
    )  # 1,80 €/kg
    piece = StoreProduct("b", "2", "Lechuga", None, Decimal("1.20"), Decimal(1), Unit.UNIT)
    offers = shelves(Offer("lechuga", bag), Offer("lechuga", piece))

    cart, single = optimise(["lechuga"], offers)

    # «1,20 €/unit < 1,80 €/kg» compares different things: the cheaper pack wins instead,
    # the same rule `savings` uses, so the choice and the saving agree
    assert cart.lines[0].product is bag and single.stores == ("a",)
    assert savings(cart, single) == 0


def test_no_stores_means_everything_is_missing() -> None:
    cart, single = optimise(ITEMS, {})
    assert cart == single and cart.missing == ("leche", "arroz") and cart.total == 0


def test_a_product_without_the_items_words_is_marked() -> None:
    assert not offer("a", "arroz", "Arroz redondo", "1").substitute
    assert offer("a", "espaguetis", "Spaghetti Hacendado", "1").substitute


def test_find_offers_looks_in_every_store() -> None:
    # Each search finds one product named like the item, so the model is never asked
    model = ScriptedModel.replying()
    providers = [MockPriceProvider("mercadona"), MockPriceProvider("dia")]

    offers = find_offers(["leche semidesnatada", "arroz redondo"], providers, model=model)

    assert {s: {i: o.product.name for i, o in shelf.items()} for s, shelf in offers.items()} == {
        "mercadona": {
            "leche semidesnatada": "Leche semidesnatada",
            "arroz redondo": "Arroz redondo",
        },
        "dia": {"leche semidesnatada": "Leche semidesnatada", "arroz redondo": "Arroz redondo"},
    }
    cart, single = optimise(["leche semidesnatada", "arroz redondo"], offers)
    assert cart.stores == ("dia",) and cart.total == Decimal("2.21")  # Dia is cheaper on both
    assert savings(cart, single) == 0
