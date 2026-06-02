"""Generate Restaurant dimension entities."""

from datetime import timedelta

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.enums import RestaurantType
from relpt_forecast.models.restaurant import Restaurant

_TYPES = list(RestaurantType)

# Capacity ranges by type (seats).
_CAPACITY = {
    RestaurantType.FAST_FOOD: (40, 80),
    RestaurantType.CASUAL: (60, 120),
    RestaurantType.FINE_DINING: (30, 60),
}


@register
class RestaurantGenerator(EntityGenerator):
    table_name = "restaurant"
    depends_on = ("region",)

    def generate(self, data: GeneratedData) -> None:
        regions = data.get_all("region")
        n = self.config.chain.num_restaurants
        start = self.config.temporal.start_date

        for i in range(n):
            region = regions[i % len(regions)]
            rtype = _TYPES[i % len(_TYPES)]
            lo, hi = _CAPACITY[rtype]

            # Most restaurants open before the data window; a few open later.
            if self.rng.random() < 0.85:
                opening = start - timedelta(days=self.rng.randint(180, 1800))
            else:
                opening = start + timedelta(days=self.rng.randint(30, 365))

            restaurant = Restaurant(
                pk=self.rng.uuid(),
                name=f"{self.config.chain.name} #{i + 1}",
                region_pk=region.pk,
                type=rtype,
                capacity=self.rng.randint(lo, hi),
                opening_date=opening,
            )
            data.add("restaurant", restaurant)
