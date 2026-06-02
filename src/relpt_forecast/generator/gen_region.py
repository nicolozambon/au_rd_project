"""Generate Region dimension entities (→ Country)."""

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.enums import Climate
from relpt_forecast.models.region import Region

_REGION_PROFILES = [
    {"name": "North",      "population": 1200, "avg_income": 42.0, "climate": Climate.CONTINENTAL},
    {"name": "Central",    "population": 2500, "avg_income": 38.0, "climate": Climate.TEMPERATE},
    {"name": "South",      "population": 1800, "avg_income": 28.0, "climate": Climate.TEMPERATE},
    {"name": "Islands",    "population": 900,  "avg_income": 25.0, "climate": Climate.ARID},
    {"name": "Metro",      "population": 4000, "avg_income": 52.0, "climate": Climate.CONTINENTAL},
]


@register
class RegionGenerator(EntityGenerator):
    table_name = "region"
    depends_on = ("country",)

    def generate(self, data: GeneratedData) -> None:
        countries = data.get_all("country")
        n = self.config.chain.num_regions
        for i in range(n):
            profile = _REGION_PROFILES[i % len(_REGION_PROFILES)]
            country = countries[i % len(countries)]
            region = Region(
                pk=self.rng.uuid(),
                name=profile["name"],
                country_pk=country.pk,
                population=profile["population"],
                avg_income=profile["avg_income"],
                climate=profile["climate"],
            )
            data.add("region", region)
