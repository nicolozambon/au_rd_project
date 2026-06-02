"""Restaurant dimension table."""

from datetime import date
from uuid import UUID

from relpt_forecast.models.base import RestaurantEntity, fk_field
from relpt_forecast.models.enums import RestaurantType


class Restaurant(RestaurantEntity):
    name: str
    region_pk: UUID = fk_field("region")
    type: RestaurantType
    capacity: int  # seats
    opening_date: date
