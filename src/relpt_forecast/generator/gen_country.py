"""Generate Country dimension entities."""

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.country import Country

_COUNTRIES = [
    {"name": "Italy", "gdp_per_capita": 35.0, "population": 60},
    {"name": "Germany", "gdp_per_capita": 48.0, "population": 83},
    {"name": "Spain", "gdp_per_capita": 30.0, "population": 47},
]


@register
class CountryGenerator(EntityGenerator):
    table_name = "country"
    depends_on = ()

    def generate(self, data: GeneratedData) -> None:
        for profile in _COUNTRIES:
            data.add("country", Country(pk=self.rng.uuid(), **profile))
