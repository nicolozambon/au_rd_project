"""Generate Employee dimension entities."""

from datetime import timedelta

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.employee import Employee
from relpt_forecast.models.enums import EmployeeRole, EmployeeSkill

_ROLES = list(EmployeeRole)
_SKILLS = list(EmployeeSkill)
_FIRST_NAMES = [
    "James", "Emma", "Alex", "Sofia", "Luke", "Fran",
    "Andrew", "Elena", "Matt", "Clara", "Leo", "Anna",
    "John", "Maria", "Fred", "Laura", "Peter", "Sara",
    "Rob", "Val", "Dave", "Marta", "Simon", "Lisa",
]


@register
class EmployeeGenerator(EntityGenerator):
    table_name = "employee"
    depends_on = ()

    def generate(self, data: GeneratedData) -> None:
        start = self.config.temporal.start_date
        # 120 employees for 40 restaurants (~3 per restaurant).
        n = self.config.chain.num_restaurants * 3
        for i in range(n):
            name = _FIRST_NAMES[i % len(_FIRST_NAMES)]
            hire = start - timedelta(days=self.rng.randint(30, 1800))
            data.add("employee", Employee(
                pk=self.rng.uuid(),
                name=f"{name}_{i}",
                role=_ROLES[i % len(_ROLES)],
                skill_level=self.rng.choice(_SKILLS),
                hire_date=hire,
            ))
