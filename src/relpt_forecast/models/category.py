"""Category dimension table. 3-hop signal: trending categories boost item sales."""

from relpt_forecast.models.base import RestaurantEntity
from relpt_forecast.models.enums import MarginTier


class Category(RestaurantEntity):
    name: str
    margin_tier: MarginTier
    is_trending: bool
