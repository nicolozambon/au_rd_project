"""Generate Campaign dimension entities."""

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.campaign import Campaign
from relpt_forecast.models.enums import CampaignChannel

_CHANNELS = list(CampaignChannel)

_CAMPAIGNS = [
    {"name": "Summer Splash",    "budget": 50.0,  "reach_multiplier": 2.0},
    {"name": "Holiday Feast",    "budget": 80.0,  "reach_multiplier": 2.5},
    {"name": "Local Flavor",     "budget": 15.0,  "reach_multiplier": 1.2},
    {"name": "Happy Hour Push",  "budget": 20.0,  "reach_multiplier": 1.5},
    {"name": "Grand Opening",    "budget": 100.0, "reach_multiplier": 3.0},
    {"name": "Weekend Special",  "budget": 10.0,  "reach_multiplier": 1.0},
    {"name": "Chef's Table",     "budget": 30.0,  "reach_multiplier": 1.8},
    {"name": "Family Sunday",    "budget": 25.0,  "reach_multiplier": 1.3},
]


@register
class CampaignGenerator(EntityGenerator):
    table_name = "campaign"
    depends_on = ()

    def generate(self, data: GeneratedData) -> None:
        for i, profile in enumerate(_CAMPAIGNS):
            data.add("campaign", Campaign(
                pk=self.rng.uuid(),
                channel=_CHANNELS[i % len(_CHANNELS)],
                **profile,
            ))
