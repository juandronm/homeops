"""Tables: households, members, products and their prices, pantry items, meal plans."""

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Numeric,
    SmallInteger,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from homeops.db.base import Base, TimestampMixin

EMBED_DIM = 1024  # bge-m3 output size


class Unit(StrEnum):
    UNIT = "unit"  # countable things: eggs, yogurts, cans
    G = "g"
    KG = "kg"
    ML = "ml"
    L = "l"


class Location(StrEnum):
    FRIDGE = "fridge"
    FREEZER = "freezer"
    PANTRY = "pantry"


def _str_enum(enum: type[StrEnum], name: str) -> Enum:
    # VARCHAR + CHECK instead of a Postgres ENUM type: adding a value later
    # is a plain constraint change, not an ALTER TYPE migration
    return Enum(
        enum,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=16,
        values_callable=lambda e: [m.value for m in e],
    )


class Household(TimestampMixin, Base):
    __tablename__ = "households"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    currency: Mapped[str] = mapped_column(String(3), server_default="EUR")
    timezone: Mapped[str] = mapped_column(String(64), server_default="Europe/Madrid")
    # Telegram group or private chat the household talks through
    telegram_chat_id: Mapped[int | None] = mapped_column(BigInteger, unique=True)
    # Proactive messages wait out quiet_from:00 to quiet_until:00 (equal: no quiet hours)
    quiet_from: Mapped[int] = mapped_column(SmallInteger, server_default="22")
    quiet_until: Mapped[int] = mapped_column(SmallInteger, server_default="8")
    muted: Mapped[list[str]] = mapped_column(ARRAY(String(50)), server_default="{}")  # job names

    members: Mapped[list["Member"]] = relationship(
        back_populates="household", cascade="all, delete-orphan", passive_deletes=True
    )
    pantry_items: Mapped[list["PantryItem"]] = relationship(
        back_populates="household", cascade="all, delete-orphan", passive_deletes=True
    )


class Member(TimestampMixin, Base):
    __tablename__ = "members"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    household_id: Mapped[int] = mapped_column(
        ForeignKey("households.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(100))
    # One Telegram account belongs to one household
    telegram_user_id: Mapped[int | None] = mapped_column(BigInteger, unique=True)
    diet: Mapped[str | None] = mapped_column(String(50))  # e.g. "vegetarian"
    allergies: Mapped[list[str]] = mapped_column(ARRAY(String(50)), server_default="{}")
    dislikes: Mapped[list[str]] = mapped_column(ARRAY(String(50)), server_default="{}")
    # e.g. {"kcal": 2000, "protein_g": 120}
    macro_targets: Mapped[dict[str, Any] | None] = mapped_column(JSONB)

    household: Mapped[Household] = relationship(back_populates="members")


class Product(TimestampMixin, Base):
    """A product as sold by a store (catalogue entry, not something in the pantry)."""

    __tablename__ = "products"
    __table_args__ = (
        UniqueConstraint("store", "external_id", name="uq_products_store_external_id"),
        CheckConstraint("unit_size > 0", name="unit_size_positive"),
        Index(
            "ix_products_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    store: Mapped[str] = mapped_column(String(50))  # "mercadona", "carrefour", …
    external_id: Mapped[str | None] = mapped_column(String(100))  # the store's own id
    name: Mapped[str] = mapped_column(String(200))
    brand: Mapped[str | None] = mapped_column(String(100))
    category: Mapped[str | None] = mapped_column(String(100), index=True)
    unit: Mapped[Unit] = mapped_column(_str_enum(Unit, "product_unit"))
    unit_size: Mapped[Decimal | None] = mapped_column(Numeric(10, 3))  # 1.5 (l), 500 (g)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBED_DIM))


class PriceSnapshot(Base):
    """A product's pack price as seen on one catalogue sync (never updated, only added)."""

    __tablename__ = "price_snapshots"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="CASCADE"), index=True
    )
    price: Mapped[Decimal] = mapped_column(Numeric(10, 2))  # euros per pack
    captured_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class PantryItem(TimestampMixin, Base):
    """Something the household has at home right now."""

    __tablename__ = "pantry_items"
    __table_args__ = (
        CheckConstraint("quantity >= 0", name="quantity_non_negative"),
        Index("ix_pantry_items_household_id_expires_at", "household_id", "expires_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    household_id: Mapped[int] = mapped_column(ForeignKey("households.id", ondelete="CASCADE"))
    # Optional link to the catalogue; receipts and chat often give only a name
    product_id: Mapped[int | None] = mapped_column(
        ForeignKey("products.id", ondelete="SET NULL"), index=True
    )
    name: Mapped[str] = mapped_column(String(200))
    quantity: Mapped[Decimal] = mapped_column(Numeric(10, 3))
    unit: Mapped[Unit] = mapped_column(_str_enum(Unit, "pantry_unit"))
    location: Mapped[Location] = mapped_column(
        _str_enum(Location, "pantry_location"), server_default=Location.PANTRY.value
    )
    purchased_at: Mapped[date | None]
    expires_at: Mapped[date | None]
    # True when expires_at was guessed from the shelf-life table, not read off the pack
    expiry_estimated: Mapped[bool] = mapped_column(server_default=text("false"))

    household: Mapped[Household] = relationship(back_populates="pantry_items")
    product: Mapped[Product | None] = relationship()


class Purchase(Base):
    """Something added to the pantry (receipt or chat), kept after it is used up:
    how often the household buys it (tools/stock.py)."""

    __tablename__ = "purchases"
    __table_args__ = (Index("ix_purchases_household_id_bought_on", "household_id", "bought_on"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    household_id: Mapped[int] = mapped_column(ForeignKey("households.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(200))
    quantity: Mapped[Decimal] = mapped_column(Numeric(10, 3))
    unit: Mapped[Unit] = mapped_column(_str_enum(Unit, "purchase_unit"))
    bought_on: Mapped[date]


class MealPlan(TimestampMixin, Base):
    """A week of lunches and dinners proposed by the meals agent."""

    __tablename__ = "meal_plans"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    household_id: Mapped[int] = mapped_column(
        ForeignKey("households.id", ondelete="CASCADE"), index=True
    )
    week_start: Mapped[date]  # first planned day
    # [{"date": "2026-11-02", "lunch": {...}, "dinner": {...}}, ...]
    days: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)


class Cart(TimestampMixin, Base):
    """A shopping cart the household approved in chat (nothing is bought automatically)."""

    __tablename__ = "carts"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    household_id: Mapped[int] = mapped_column(
        ForeignKey("households.id", ondelete="CASCADE"), index=True
    )
    # [{"item": "leche", "store": "mercadona", "external_id": "10381", "price": "4.98", ...}]
    lines: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    total: Mapped[Decimal] = mapped_column(Numeric(10, 2))  # euros
    savings: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))  # vs the best single store


class Expense(TimestampMixin, Base):
    """Money really spent: one row per confirmed receipt.

    Approved carts are not here: they are only planned until a receipt shows the
    shopping happened (see `carts`), so the same purchase is never counted twice.
    """

    __tablename__ = "expenses"
    __table_args__ = (CheckConstraint("amount > 0", name="amount_positive"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    household_id: Mapped[int] = mapped_column(
        ForeignKey("households.id", ondelete="CASCADE"), index=True
    )
    amount: Mapped[Decimal] = mapped_column(Numeric(10, 2))  # euros
    store: Mapped[str | None] = mapped_column(String(100))
    spent_on: Mapped[date]
    # What it cost per spending category, adding up to `amount`: {"Lácteos y huevos": "3.20"}
    by_category: Mapped[dict[str, str]] = mapped_column(JSONB, server_default=text("'{}'"))


class Budget(TimestampMixin, Base):
    """A spending limit for one month: the whole month, or one category of it."""

    __tablename__ = "budgets"
    __table_args__ = (
        # NULLS NOT DISTINCT: only one whole-month budget (category NULL) per month
        UniqueConstraint("household_id", "month", "category", postgresql_nulls_not_distinct=True),
        CheckConstraint("amount > 0", name="amount_positive"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    household_id: Mapped[int] = mapped_column(
        ForeignKey("households.id", ondelete="CASCADE"), index=True
    )
    month: Mapped[date]  # its first day
    category: Mapped[str | None] = mapped_column(String(50))  # None: the whole month
    amount: Mapped[Decimal] = mapped_column(Numeric(10, 2))  # euros


class Chore(TimestampMixin, Base):
    """A recurring home task («cambiar el filtro de la campana cada 3 meses»).

    It comes back `every_days` after the day it was last done (tools/chores.py).
    """

    __tablename__ = "chores"
    __table_args__ = (CheckConstraint("every_days > 0", name="every_days_positive"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    household_id: Mapped[int] = mapped_column(
        ForeignKey("households.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(200))
    every_days: Mapped[int]
    next_due: Mapped[date]


class JobRun(Base):
    """When each scheduled job last ran, so a run missed while the bot was off is caught up."""

    __tablename__ = "job_runs"

    name: Mapped[str] = mapped_column(String(50), primary_key=True)
    ran_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
