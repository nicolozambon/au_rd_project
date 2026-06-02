"""Country dimension table (top of hierarchy)."""

from relpt_forecast.models.base import RestaurantEntity


class Country(RestaurantEntity):
    name: str
    gdp_per_capita: float  # thousands EUR
    population: int  # millions
