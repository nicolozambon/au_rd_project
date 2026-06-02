"""Generate Category dimension entities."""

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.category import Category
from relpt_forecast.models.enums import MarginTier

_CATEGORIES = [
    {"name": "appetizer", "margin_tier": MarginTier.HIGH,   "is_trending": False},
    {"name": "main",      "margin_tier": MarginTier.MEDIUM, "is_trending": False},
    {"name": "dessert",   "margin_tier": MarginTier.HIGH,   "is_trending": True},
    {"name": "drink",     "margin_tier": MarginTier.HIGH,   "is_trending": False},
    {"name": "side",      "margin_tier": MarginTier.LOW,    "is_trending": False},
]


@register
class CategoryGenerator(EntityGenerator):
    table_name = "category"
    depends_on = ()

    def generate(self, data: GeneratedData) -> None:
        for profile in _CATEGORIES:
            data.add("category", Category(pk=self.rng.uuid(), **profile))
