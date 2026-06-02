"""StaffAssignment event table (→ Restaurant, → Employee)."""

from datetime import date
from uuid import UUID

from relpt_forecast.models.base import RestaurantEntity, fk_field


class StaffAssignment(RestaurantEntity):
    restaurant_pk: UUID = fk_field("restaurant")
    employee_pk: UUID = fk_field("employee")
    start_date: date
    end_date: date | None = None  # None = still active
