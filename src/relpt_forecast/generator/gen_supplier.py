"""Generate Supplier dimension entities (→ Region)."""

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.enums import SupplierReliability
from relpt_forecast.models.supplier import Supplier

_RELIABILITIES = list(SupplierReliability)
_NAMES = [
    "FreshFarms", "MeatMasters", "SeaHarvest", "DairyDirect",
    "BakersGuild", "SpiceRoute", "OrganicOrigin", "PastaPerfect",
    "WineVault", "BrewCraft",
]


@register
class SupplierGenerator(EntityGenerator):
    table_name = "supplier"
    depends_on = ("region",)

    def generate(self, data: GeneratedData) -> None:
        regions = data.get_all("region")
        for i, name in enumerate(_NAMES):
            region = regions[i % len(regions)]
            data.add("supplier", Supplier(
                pk=self.rng.uuid(),
                name=name,
                region_pk=region.pk,
                reliability=_RELIABILITIES[i % len(_RELIABILITIES)],
                lead_time_days=self.rng.randint(1, 7),
            ))
