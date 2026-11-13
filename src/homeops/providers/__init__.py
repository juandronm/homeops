"""Supermarket price data behind one interface (`PriceProvider`), one adapter per source."""

from sqlalchemy.orm import Session

from homeops.config import get_settings
from homeops.providers.base import PriceProvider, StoreProduct
from homeops.providers.mercadona import MercadonaProvider
from homeops.providers.mock import MockPriceProvider, mock_stores


def price_providers(session: Session) -> list[PriceProvider]:
    """The stores carts are priced in, as `PRICE_PROVIDER` says."""
    if get_settings().price_provider == "mock":
        return [MockPriceProvider(store) for store in mock_stores()]
    return [MercadonaProvider(session)]


__all__ = [
    "MercadonaProvider",
    "MockPriceProvider",
    "PriceProvider",
    "StoreProduct",
    "price_providers",
]
