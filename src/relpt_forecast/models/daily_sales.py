"""DailySales fact table."""

from datetime import date
from uuid import UUID

from relpt_forecast.models.base import RestaurantEntity, fk_field


class DailySales(RestaurantEntity):
    restaurant_pk: UUID = fk_field("restaurant")
    menu_item_pk: UUID = fk_field("menu_item")
    date: date
    quantity: int
    revenue: float
