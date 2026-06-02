"""Region dimension table (→ Country)."""

from uuid import UUID

from relpt_forecast.models.base import RestaurantEntity, fk_field
from relpt_forecast.models.enums import Climate


class Region(RestaurantEntity):
    name: str
    country_pk: UUID = fk_field("country")
    population: int  # thousands
    avg_income: float  # annual, thousands EUR
    climate: Climate
