"""Supermarket price data behind one interface (`PriceProvider`), one adapter per source."""

from homeops.providers.base import PriceProvider, StoreProduct
from homeops.providers.mock import MockPriceProvider

__all__ = ["MockPriceProvider", "PriceProvider", "StoreProduct"]
