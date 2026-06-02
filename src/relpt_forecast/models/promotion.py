"""Promotion event table (→ Restaurant, → Campaign)."""

from datetime import date
from uuid import UUID

from relpt_forecast.models.base import RestaurantEntity, fk_field
from relpt_forecast.models.enums import PromotionType


class Promotion(RestaurantEntity):
    restaurant_pk: UUID = fk_field("restaurant")
    campaign_pk: UUID = fk_field("campaign")
    type: PromotionType
    discount_pct: float
    start_date: date
    end_date: date
