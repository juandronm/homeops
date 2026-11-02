"""Shopping list -> cart: the cheapest products, in one store or split across a few.

    ["leche", "arroz"] -> find_offers (a model pick per item and store) -> optimise (plain code)

The model only says which product an item is (`best_match`). Prices, totals
and the choice of stores are arithmetic, so the same offers always give the
same cart.

shortcut: one pack per item, because the meal plan's shopping list has names
but no amounts; choose pack sizes once the plan has quantities.
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations

from langchain_core.language_models import BaseChatModel

from homeops.providers.base import PriceProvider, StoreProduct
from homeops.providers.matching import best_match, describe
from homeops.tools.matching import contains
from homeops.units import convert


@dataclass(frozen=True, slots=True)
class Offer:
    item: str  # as the shopping list says it
    product: StoreProduct

    @property
    def substitute(self) -> bool:
        """The product's name lacks some of the item's words: show it so the user can check."""
        return not contains(self.product.name, self.item)


Offers = dict[str, dict[str, Offer]]  # store -> item -> the product it would sell


@dataclass(frozen=True, slots=True)
class Cart:
    lines: tuple[Offer, ...]  # each item from the `stores` one with the lowest €/kg, €/l or €/unit
    missing: tuple[str, ...]  # items none of `stores` sells
    stores: tuple[str, ...]  # the stores the lines come from

    @property
    def total(self) -> Decimal:
        return sum((line.product.price for line in self.lines), Decimal(0))


def find_offers(
    items: Sequence[str], providers: Sequence[PriceProvider], *, model: BaseChatModel | None = None
) -> Offers:
    """What each store would sell for each item (an item it lacks is left out)."""
    offers: Offers = {}
    for provider in providers:
        found = ((item, best_match(provider, item, model=model)) for item in items)
        offers[provider.store] = {item: Offer(item, p) for item, p in found if p is not None}
    return offers


def _cost(offer: Offer, by_unit: bool) -> Decimal:
    return offer.product.unit_price if by_unit else offer.product.price


def _cart(
    items: Sequence[str], offers: Offers, stores: Sequence[str], by_unit: dict[str, bool]
) -> Cart:
    lines, missing = [], []
    for item in items:
        here = [offers[store][item] for store in stores if item in offers[store]]
        if here:
            lines.append(min(here, key=lambda o: (_cost(o, by_unit[item]), o.product.price)))
        else:
            missing.append(item)
    used = tuple(s for s in stores if any(line.product.store == s for line in lines))
    return Cart(tuple(lines), tuple(missing), used)


def optimise(items: Sequence[str], offers: Offers, *, max_stores: int = 2) -> tuple[Cart, Cart]:
    """(the best cart from at most `max_stores` stores, the best single-store cart).

    Best = fewest missing items, then the lowest cost, then the lowest total, then
    the fewest stores. An item's cost is its €/kg, €/l or €/unit, so a smaller pack
    never looks cheaper (a 1 l bottle is not cheaper oil than a 5 l jug). When
    stores price it in different units (lettuce per kg here, per piece there),
    those can't be compared, so its cost is the pack price, as in `savings`.
    Every combination is tried: a household compares a handful of stores at most.
    """
    if not offers:
        nothing = Cart((), tuple(items), ())
        return nothing, nothing
    # Decided once per item over every store, so choosing and ranking agree
    by_unit = {
        item: len({shelf[item].product.price_unit for shelf in offers.values() if item in shelf})
        <= 1
        for item in items
    }

    def best(size: int) -> Cart:
        carts = (
            _cart(items, offers, stores, by_unit)
            for n in range(1, size + 1)
            for stores in combinations(sorted(offers), n)
        )
        return min(
            carts,
            key=lambda c: (
                len(c.missing),
                sum((_cost(line, by_unit[line.item]) for line in c.lines), Decimal(0)),
                c.total,
                len(c.stores),
            ),
        )

    return best(max(max_stores, 1)), best(1)


def _amount(product: StoreProduct) -> Decimal:
    """What one pack holds in its price unit: 5000 ml -> 5 (l)."""
    return convert(product.unit_size, product.unit, product.price_unit)


def savings(cart: Cart, single: Cart) -> Decimal | None:
    """What the cart's packs would cost more at the best single store; None when they
    don't buy the same items. Same amounts on both sides, so a smaller pack is no saving."""
    if cart.missing != single.missing:
        return None
    alone = {line.item: line.product for line in single.lines}
    there = Decimal(0)
    for line in cart.lines:
        mine, theirs = line.product, alone[line.item]
        if mine.price_unit == theirs.price_unit:
            there += theirs.price / _amount(theirs) * _amount(mine)
        else:  # €/kg against €/unit: nothing fair to scale, compare the packs
            there += theirs.price
    return (there - cart.total).quantize(Decimal("0.01"))


def main(argv: list[str] | None = None) -> int:
    """`uv run python -m homeops.optimisation.cart leche arroz huevos [--mock]`"""
    parser = argparse.ArgumentParser(description="Price a shopping list.")
    parser.add_argument("items", nargs="+")
    parser.add_argument("--mock", action="store_true", help="the invented two-store catalogue")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    from homeops.db.session import session_scope
    from homeops.providers import MercadonaProvider, MockPriceProvider
    from homeops.providers.mock import mock_stores

    with session_scope() as session:
        providers: list[PriceProvider] = (
            [MockPriceProvider(s) for s in mock_stores()]
            if args.mock
            else [MercadonaProvider(session)]
        )
        cart, single = optimise(args.items, find_offers(args.items, providers))
    for line in cart.lines:
        mark = "≈ " if line.substitute else ""
        print(f"{line.item:22} {mark}{line.product.store}: {describe(line.product)}")
    print(f"\nTotal {cart.total} € in {', '.join(cart.stores) or 'no store'}")
    if cart.missing:
        print(f"Not found: {', '.join(cart.missing)}")
    if (saved := savings(cart, single)) and saved > 0:
        print(f"Saves {saved} € over the same amounts at {', '.join(single.stores)} alone")
    return 0


if __name__ == "__main__":
    sys.exit(main())
