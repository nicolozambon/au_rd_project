"""Generate StaffAssignment event entities (→ Restaurant, → Employee)."""

from datetime import timedelta

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.staff_assignment import StaffAssignment


@register
class StaffAssignmentGenerator(EntityGenerator):
    table_name = "staff_assignment"
    depends_on = ("restaurant", "employee")

    def generate(self, data: GeneratedData) -> None:
        restaurants = data.get_all("restaurant")
        employees = data.get_all("employee")
        start = self.config.temporal.start_date
        end = self.config.temporal.end_date

        # Assign ~3 employees per restaurant with rotation.
        emp_idx = 0
        for rest in restaurants:
            n_staff = max(2, rest.capacity // 20)
            for _ in range(n_staff):
                emp = employees[emp_idx % len(employees)]
                emp_idx += 1

                assign_start = max(emp.hire_date, start)
                # 70% stay entire period, 30% leave partway.
                if self.rng.random() < 0.70:
                    assign_end = None
                else:
                    assign_end = assign_start + timedelta(
                        days=self.rng.randint(90, 600)
                    )
                    if assign_end > end:
                        assign_end = None

                data.add("staff_assignment", StaffAssignment(
                    pk=self.rng.uuid(),
                    restaurant_pk=rest.pk,
                    employee_pk=emp.pk,
                    start_date=assign_start,
                    end_date=assign_end,
                ))

                # If employee left, assign a replacement.
                if assign_end is not None and assign_end < end:
                    new_emp = employees[(emp_idx + len(restaurants)) % len(employees)]
                    data.add("staff_assignment", StaffAssignment(
                        pk=self.rng.uuid(),
                        restaurant_pk=rest.pk,
                        employee_pk=new_emp.pk,
                        start_date=assign_end + timedelta(days=self.rng.randint(1, 14)),
                        end_date=None,
                    ))
