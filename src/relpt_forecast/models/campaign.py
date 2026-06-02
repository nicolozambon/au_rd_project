"""Campaign dimension table. 3-hop signal: well-funded campaigns amplify promotion effect."""

from relpt_forecast.models.base import RestaurantEntity
from relpt_forecast.models.enums import CampaignChannel


class Campaign(RestaurantEntity):
    name: str
    channel: CampaignChannel
    budget: float  # EUR thousands
    reach_multiplier: float  # 1.0 = normal, 2.0 = double reach
