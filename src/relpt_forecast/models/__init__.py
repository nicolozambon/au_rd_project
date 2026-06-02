"""Restaurant domain entity models (v2 — 10-table schema, 3+ hops)."""

from relpt_forecast.models.base import RestaurantEntity, fk_field
from relpt_forecast.models.campaign import Campaign
from relpt_forecast.models.category import Category
from relpt_forecast.models.country import Country
from relpt_forecast.models.daily_sales import DailySales
from relpt_forecast.models.employee import Employee
from relpt_forecast.models.menu_item import MenuItem
from relpt_forecast.models.promotion import Promotion
from relpt_forecast.models.region import Region
from relpt_forecast.models.restaurant import Restaurant
from relpt_forecast.models.staff_assignment import StaffAssignment
from relpt_forecast.models.supplier import Supplier

ALL_ENTITY_TYPES: list[type[RestaurantEntity]] = [
    Country,
    Region,
    Supplier,
    Category,
    MenuItem,
    Employee,
    Restaurant,
    Campaign,
    Promotion,
    StaffAssignment,
    DailySales,
]

__all__ = [
    "RestaurantEntity", "fk_field",
    "Country", "Region", "Supplier", "Category", "MenuItem",
    "Employee", "Restaurant", "Campaign", "Promotion",
    "StaffAssignment", "DailySales",
    "ALL_ENTITY_TYPES",
]
