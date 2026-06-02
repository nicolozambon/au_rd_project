"""MenuItem dimension table (→ Category, → Supplier)."""

from uuid import UUID

from relpt_forecast.models.base import RestaurantEntity, fk_field


class MenuItem(RestaurantEntity):
    name: str
    category_pk: UUID = fk_field("category")
    primary_supplier_pk: UUID = fk_field("supplier")
    base_price: float  # EUR
    cost: float  # EUR
