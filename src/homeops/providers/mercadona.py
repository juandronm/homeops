"""Mercadona prices from its public, unofficial web-shop API, kept in Postgres.

`uv run python -m homeops.providers.mercadona` walks the catalogue (~150
categories, one request per second) and stores products and today's prices.
`MercadonaProvider` then searches the stored catalogue, with no network calls.
"""

import itertools
import logging
import time
from collections.abc import Iterable, Iterator
from decimal import Decimal, InvalidOperation
from typing import Any, cast

import httpx
from sqlalchemy import func, select
from sqlalchemy import insert as sa_insert
from sqlalchemy.dialects.postgresql import distinct_on, insert
from sqlalchemy.orm import Session

from homeops.db.models import PriceSnapshot, Product, Unit
from homeops.db.session import session_scope
from homeops.providers.base import StoreProduct
from homeops.tools.matching import matches

log = logging.getLogger(__name__)

STORE = "mercadona"
API_URL = "https://tienda.mercadona.es/api/"
# Formats seen in the catalogue: kg, l, ud. Stored as g / ml so tiny packs
# (0.0004 kg of saffron) don't round to 0 in products.unit_size (3 decimals)
_UNITS = {"kg": Unit.G, "g": Unit.G, "l": Unit.ML, "ml": Unit.ML, "ud": Unit.UNIT}
_FACTOR = {"kg": 1000, "l": 1000}


def parse_product(raw: dict[str, Any]) -> StoreProduct | None:
    """One product of the API as a `StoreProduct`; None when it is incomplete or odd.

    `price_instructions.unit_price` is the pack price despite its name, and
    `unit_size` is what the pack holds in `size_format` (6.0 l for six bricks, stored as 6000 ml).
    """
    try:
        info = raw["price_instructions"]
        price = Decimal(str(info["unit_price"]).strip())
        size = Decimal(str(info["unit_size"])) * _FACTOR.get(info["size_format"], 1)
        unit = _UNITS[info["size_format"]]
        name = str(raw["display_name"]).strip()[:200]
        external_id = str(raw["id"])
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return None  # store data is untrusted: skip what doesn't parse
    if price <= 0 or size < Decimal("0.001") or not name:
        return None
    return StoreProduct(STORE, external_id, name, None, price, size, unit)


def fetch_catalogue(client: httpx.Client, delay: float = 1.0) -> Iterator[tuple[StoreProduct, str]]:
    """Every product with its category name, waiting `delay` seconds between requests."""

    def get(path: str) -> Any:
        # Retries timeouts, dropped connections and busy answers (429, 5xx): 3 tries in all
        for tries_left in (2, 1, 0):
            try:
                response = client.get(path)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if not tries_left or (status != 429 and status < 500):
                    raise
            except httpx.TransportError:
                if not tries_left:
                    raise
            time.sleep(delay * 5)

    sections = get("categories/")["results"]
    for category in (c for section in sections for c in section["categories"]):
        time.sleep(delay)
        log.info("Mercadona: %s", category["name"])
        for sub in get(f"categories/{category['id']}/")["categories"]:
            for raw in sub["products"]:
                if product := parse_product(raw):
                    yield product, str(sub["name"])[:100]


def sync_catalogue(session: Session, items: Iterable[tuple[StoreProduct, str]]) -> int:
    """Upserts the products and adds one price snapshot each. Returns how many."""
    # A product can sit in two categories; the upsert needs each key once
    unique = {p.external_id: (p, category) for p, category in items}
    # shortcut: a snapshot on every sync even if the price didn't change; dedupe if the table grows
    for chunk in itertools.batched(unique.values(), 1000):  # stays under Postgres' parameter limit
        rows = [
            {
                "store": p.store,
                "external_id": p.external_id,
                "name": p.name,
                "brand": p.brand,
                "category": category,
                "unit": p.unit,
                "unit_size": p.unit_size,
            }
            for p, category in chunk
        ]
        stmt = insert(Product).values(rows)
        upsert = stmt.on_conflict_do_update(
            constraint="uq_products_store_external_id",
            set_={
                col: stmt.excluded[col]
                for col in ("name", "brand", "category", "unit", "unit_size")
            },
        ).returning(Product.external_id, Product.id)
        ids: dict[str | None, int] = dict(session.execute(upsert).all())
        prices = [{"product_id": ids[p.external_id], "price": p.price} for p, _ in chunk]
        session.execute(sa_insert(PriceSnapshot), prices)
    return len(unique)


class MercadonaProvider:
    """Searches the catalogue last synced into Postgres, at its latest prices."""

    store = STORE

    def __init__(self, session: Session) -> None:
        # A sync is one transaction, so its snapshots share one `captured_at`; products
        # missing from the newest sync are no longer sold and are left out
        last_sync = (
            select(func.max(PriceSnapshot.captured_at))
            .join(Product)
            .where(Product.store == STORE)
            .scalar_subquery()
        )
        latest = (
            select(Product, PriceSnapshot.price)
            .join(PriceSnapshot, PriceSnapshot.product_id == Product.id)
            .where(
                Product.store == STORE,
                Product.external_id.is_not(None),
                Product.unit_size.is_not(None),
                PriceSnapshot.captured_at == last_sync,
            )
            .order_by(PriceSnapshot.product_id, PriceSnapshot.id.desc())
            .ext(distinct_on(PriceSnapshot.product_id))
        )
        # shortcut: whole catalogue (~5k rows) in memory; becomes a pgvector query with embeddings
        self.products = [
            StoreProduct(
                STORE,
                str(row.external_id),
                row.name,
                row.brand,
                price,
                cast(Decimal, row.unit_size),  # not NULL: filtered in the query
                row.unit,
            )
            for row, price in session.execute(latest)
        ]

    def search(self, query: str, limit: int = 5) -> list[StoreProduct]:
        found = [p for p in self.products if matches(query, p.name)]
        return sorted(found, key=lambda p: (p.unit_price, p.name))[:limit]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per category is enough
    headers = {"User-Agent": "HomeOps/0.1 (personal household assistant)"}
    with (
        httpx.Client(base_url=API_URL, headers=headers, timeout=30) as client,
        session_scope() as session,
    ):
        count = sync_catalogue(session, fetch_catalogue(client))
    print(f"Mercadona: {count} products synced")


if __name__ == "__main__":
    main()
