from decimal import Decimal

import pytest

from homeops.db.models import Unit
from homeops.optimisation.cart import Offer, optimise
from homeops.providers.base import StoreProduct
from homeops.tools.shopping import CartLine, PendingCart, format_cart, lines_to_drop


def line(item: str, name: str, price: str, store: str = "mercadona") -> CartLine:
    return CartLine(
        item=item,
        store=store,
        external_id=item,
        name=name,
        price=Decimal(price),
        unit_size=Decimal(1000),
        unit=Unit.G,
        substitute=item.lower() not in name.lower(),
    )


CART = PendingCart(
    key="k",
    lines=[line("arroz", "Arroz redondo", "1.20"), line("espaguetis", "Spaghetti", "1.00", "dia")],
    missing=["merluza"],
    savings=Decimal("0.40"),
)


def test_summary_lists_lines_stores_substitutes_missing_and_savings() -> None:
    text = format_cart(CART)

    assert text.startswith("🛒 Compra: 2,20 € en Mercadona y Dia")
    assert "1. Arroz redondo — 1000 g · 1,20 € · Mercadona" in text
    assert "2. ≈ Spaghetti (por «espaguetis») — 1000 g · 1,00 € · Dia" in text
    assert "No lo he encontrado: merluza." in text
    assert "Ahorras 0,40 €" in text
    assert text.endswith("«quita el 3».")


def test_one_store_hides_the_store_on_each_line() -> None:
    single = PendingCart(key="k", lines=[line("arroz", "Arroz redondo", "1.20")])
    assert "1. Arroz redondo — 1000 g · 1,20 €\n" in format_cart(single)


def test_removing_a_line_drops_the_saving() -> None:
    cart = CART.model_copy(deep=True)

    removed = cart.remove(2)

    assert removed.name == "Spaghetti" and cart.total == Decimal("1.20")
    assert cart.savings is None  # it was for the whole cart
    with pytest.raises(IndexError, match="no line 5"):
        cart.remove(5)


def test_build_keeps_the_optimiser_choice_and_only_a_real_saving() -> None:
    def offer(store: str, price: str) -> Offer:
        product = StoreProduct(store, store, "Leche", None, Decimal(price), Decimal(1), Unit.L)
        return Offer("leche", product)

    offers = {"a": {"leche": offer("a", "0.90")}, "b": {"leche": offer("b", "1.00")}}

    pending = PendingCart.build(*optimise(["leche"], offers))

    assert [(item.store, item.price) for item in pending.lines] == [("a", Decimal("0.90"))]
    assert pending.savings is None  # one store is already the best: nothing to boast
    assert len(pending.key) == 8


def test_a_note_goes_just_before_the_question() -> None:
    text = format_cart(CART, note="⚠️ Presupuesto de noviembre: …")
    assert text.endswith(
        "Ahorras 0,40 € repartiendo la compra.\n\n⚠️ Presupuesto de noviembre: …\n\n"
        "¿La apruebo? Responde «sí», o corrige, p. ej. «quita el 3»."
    )


def _cart(*prices: str) -> PendingCart:
    return PendingCart(key="k", lines=[line(f"p{n}", f"P{n}", p) for n, p in enumerate(prices, 1)])


@pytest.mark.parametrize(
    ("prices", "over", "drop"),
    [
        (("5.00", "1.00", "0.60"), "0.50", [3]),  # one line is enough: the cheapest that is
        (("5.00", "1.00", "0.60"), "5.50", [1, 2]),  # else the dearest first
        (("5.00", "1.00"), "6.00", []),  # only an empty cart would fit
        (("5.00", "1.00"), "9.00", []),  # nothing fits: the month is already over
    ],
)
def test_lines_to_drop_to_fit_the_budget(
    prices: tuple[str, ...], over: str, drop: list[int]
) -> None:
    assert lines_to_drop(_cart(*prices), Decimal(over)) == drop


def test_the_cheaper_cart_drops_the_suggested_lines() -> None:
    cart = _cart("5.00", "1.00", "0.60")
    cart.drop = [1, 3]

    cheaper = cart.cheaper()

    assert [item.name for item in cheaper.lines] == ["P2"] and cheaper.drop == []
    assert len(cart.lines) == 3  # the pending cart is unchanged, for a retry
