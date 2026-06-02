"""Supplier dimension table (→ Region). 3-hop signal source."""

from uuid import UUID

from relpt_forecast.models.base import RestaurantEntity, fk_field
from relpt_forecast.models.enums import SupplierReliability


class Supplier(RestaurantEntity):
    name: str
    region_pk: UUID = fk_field("region")
    reliability: SupplierReliability
    lead_time_days: int
