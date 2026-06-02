"""Employee dimension table. 3-hop signal: skill affects restaurant revenue."""

from datetime import date

from relpt_forecast.models.base import RestaurantEntity
from relpt_forecast.models.enums import EmployeeRole, EmployeeSkill


class Employee(RestaurantEntity):
    name: str
    role: EmployeeRole
    skill_level: EmployeeSkill
    hire_date: date
