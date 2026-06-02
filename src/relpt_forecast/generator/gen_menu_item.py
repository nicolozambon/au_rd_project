"""Generate MenuItem dimension entities (→ Category, → Supplier)."""

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.menu_item import MenuItem

_ITEMS = [
    ("Bruschetta",       8.0,  2.5),
    ("Soup du Jour",     7.0,  2.0),
    ("Caesar Salad",     9.0,  3.0),
    ("Spring Rolls",     7.5,  2.0),
    ("Calamari",         10.0, 3.5),
    ("Margherita",       12.0, 3.5),
    ("Grilled Salmon",   18.0, 7.0),
    ("Burger Deluxe",    14.0, 5.0),
    ("Pasta Carbonara",  13.0, 4.0),
    ("Steak Frites",     22.0, 9.0),
    ("Risotto",          15.0, 4.5),
    ("Fish & Chips",     13.5, 4.5),
    ("Tiramisu",         7.0,  2.0),
    ("Panna Cotta",      6.5,  1.5),
    ("Gelato",           5.0,  1.0),
    ("Creme Brulee",     8.0,  2.5),
    ("Espresso",         3.0,  0.5),
    ("House Wine",       6.0,  1.5),
    ("Craft Beer",       5.5,  1.5),
    ("Lemonade",         4.0,  0.8),
    ("Cocktail",         9.0,  2.5),
    ("Fries",            4.0,  1.0),
    ("Mixed Salad",      5.0,  1.5),
    ("Garlic Bread",     3.5,  0.8),
    ("Grilled Veg",      5.5,  1.5),
]


@register
class MenuItemGenerator(EntityGenerator):
    table_name = "menu_item"
    depends_on = ("category", "supplier")

    def generate(self, data: GeneratedData) -> None:
        categories = data.get_all("category")
        suppliers = data.get_all("supplier")
        target = self.config.chain.num_menu_items

        for i in range(min(target, len(_ITEMS))):
            name, price, cost = _ITEMS[i]
            price_var = price * (1 + self.rng.uniform(-0.10, 0.10))
            cost_var = cost * (1 + self.rng.uniform(-0.10, 0.10))

            category = categories[i % len(categories)]
            supplier = suppliers[i % len(suppliers)]

            data.add("menu_item", MenuItem(
                pk=self.rng.uuid(),
                name=name,
                category_pk=category.pk,
                primary_supplier_pk=supplier.pk,
                base_price=round(price_var, 2),
                cost=round(cost_var, 2),
            ))
