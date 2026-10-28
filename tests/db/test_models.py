from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from homeops.db import EMBED_DIM, Household, Location, Member, PantryItem, Product, Unit

pytestmark = pytest.mark.db


def _household(session: Session, chat_id: int | None = 1001) -> Household:
    household = Household(name="Casa García", telegram_chat_id=chat_id)
    session.add(household)
    session.flush()
    return household


def _vector(*head: float) -> list[float]:
    return [*head, *[0.0] * (EMBED_DIM - len(head))]


def test_household_with_members_and_pantry_gets_defaults(session: Session) -> None:
    household = _household(session)
    household.members.append(Member(name="Ana", telegram_user_id=42))
    household.pantry_items.append(
        PantryItem(name="Leche entera", quantity=Decimal("2"), unit=Unit.L)
    )
    session.commit()
    session.expire_all()

    loaded = session.scalars(select(Household)).one()
    assert (loaded.currency, loaded.timezone) == ("EUR", "Europe/Madrid")
    assert loaded.created_at is not None

    member = loaded.members[0]
    assert (member.allergies, member.dislikes, member.macro_targets) == ([], [], None)

    item = loaded.pantry_items[0]
    assert item.unit is Unit.L
    assert item.location is Location.PANTRY
    assert item.expiry_estimated is False
    assert item.quantity == Decimal("2.000")


def test_deleting_household_deletes_its_members_and_pantry(session: Session) -> None:
    household = _household(session)
    household.members.append(Member(name="Ana"))
    household.pantry_items.append(PantryItem(name="Huevos", quantity=Decimal(12), unit=Unit.UNIT))
    session.flush()

    # Bulk delete skips the ORM, so this checks the ON DELETE CASCADE in the database
    session.execute(delete(Household))

    assert session.scalars(select(Member)).all() == []
    assert session.scalars(select(PantryItem)).all() == []


def test_deleting_product_keeps_pantry_item(session: Session) -> None:
    household = _household(session)
    product = Product(store="mercadona", external_id="3400", name="Yogur natural", unit=Unit.UNIT)
    item = PantryItem(
        household=household, product=product, name="Yogur", quantity=Decimal(4), unit=Unit.UNIT
    )
    session.add(item)
    session.flush()

    session.execute(delete(Product))
    session.expire_all()

    assert session.get_one(PantryItem, item.id).product_id is None


def test_pantry_item_keeps_dates_and_location(session: Session) -> None:
    household = _household(session)
    item = PantryItem(
        household=household,
        name="Pechuga de pollo",
        quantity=Decimal("0.5"),
        unit=Unit.KG,
        location=Location.FREEZER,
        purchased_at=date(2026, 10, 28),
        expires_at=date(2027, 1, 28),
        expiry_estimated=True,
    )
    session.add(item)
    session.flush()
    session.expire_all()

    loaded = session.get_one(PantryItem, item.id)
    assert loaded.location is Location.FREEZER
    assert (loaded.purchased_at, loaded.expires_at) == (date(2026, 10, 28), date(2027, 1, 28))
    assert loaded.expiry_estimated is True


@pytest.mark.parametrize(
    "sql",
    [
        pytest.param(
            "INSERT INTO pantry_items (household_id, name, quantity, unit) "
            "VALUES (:hid, 'Leche', -1, 'l')",
            id="negative-quantity",
        ),
        pytest.param(
            "INSERT INTO pantry_items (household_id, name, quantity, unit) "
            "VALUES (:hid, 'Leche', 1, 'litros')",
            id="unknown-unit",
        ),
        pytest.param(
            "INSERT INTO pantry_items (household_id, name, quantity, unit, location) "
            "VALUES (:hid, 'Leche', 1, 'l', 'garage')",
            id="unknown-location",
        ),
        pytest.param(
            "INSERT INTO pantry_items (household_id, name, quantity, unit) "
            "VALUES (-1, 'Leche', 1, 'l')",
            id="missing-household",
        ),
        pytest.param(
            "INSERT INTO products (store, name, unit, unit_size) VALUES ('dia', 'Agua', 'l', 0)",
            id="zero-unit-size",
        ),
    ],
)
def test_database_rejects_invalid_rows(session: Session, sql: str) -> None:
    household = _household(session)

    with pytest.raises(IntegrityError):
        session.execute(text(sql), {"hid": household.id})


def test_telegram_ids_are_unique(session: Session) -> None:
    _household(session, chat_id=555)

    with pytest.raises(IntegrityError):
        _household(session, chat_id=555)


def test_store_product_ids_are_unique(session: Session) -> None:
    session.add(Product(store="lidl", external_id="77", name="Pan", unit=Unit.UNIT))
    session.flush()

    session.add(Product(store="lidl", external_id="77", name="Pan bis", unit=Unit.UNIT))
    with pytest.raises(IntegrityError):
        session.flush()


def test_products_are_ranked_by_embedding_similarity(session: Session) -> None:
    session.add_all(
        [
            Product(store="dia", name="Leche", unit=Unit.L, embedding=_vector(1.0, 0.0)),
            Product(store="dia", name="Pan", unit=Unit.UNIT, embedding=_vector(0.0, 1.0)),
            Product(store="dia", name="Batido", unit=Unit.L, embedding=_vector(0.9, 0.2)),
        ]
    )
    session.flush()

    query = _vector(1.0, 0.05)
    ranked = session.scalars(
        select(Product.name).order_by(Product.embedding.cosine_distance(query)).limit(2)
    ).all()

    assert ranked == ["Leche", "Batido"]
