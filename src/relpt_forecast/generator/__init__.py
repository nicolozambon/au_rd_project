"""Synthetic restaurant chain data generator (v2 — 10 tables, 3+ hops)."""

from relpt_forecast.generator.base import GeneratedData
from relpt_forecast.generator.config import RestaurantConfig
from relpt_forecast.generator.random import SeededRandom
from relpt_forecast.generator.registry import topological_order

# Import all generators so the @register decorators fire.
import relpt_forecast.generator.gen_country  # noqa: F401
import relpt_forecast.generator.gen_region  # noqa: F401
import relpt_forecast.generator.gen_supplier  # noqa: F401
import relpt_forecast.generator.gen_category  # noqa: F401
import relpt_forecast.generator.gen_menu_item  # noqa: F401
import relpt_forecast.generator.gen_employee  # noqa: F401
import relpt_forecast.generator.gen_restaurant  # noqa: F401
import relpt_forecast.generator.gen_campaign  # noqa: F401
import relpt_forecast.generator.gen_promotion  # noqa: F401
import relpt_forecast.generator.gen_staff_assignment  # noqa: F401
import relpt_forecast.generator.gen_daily_sales  # noqa: F401


def generate(config: RestaurantConfig | None = None) -> GeneratedData:
    """Generate a complete synthetic restaurant chain dataset."""
    if config is None:
        config = RestaurantConfig()
    rng = SeededRandom(config.seed)
    data = GeneratedData()

    for gen_cls in topological_order():
        gen = gen_cls(config, rng)
        gen.generate(data)

    return data


__all__ = ["generate", "GeneratedData", "RestaurantConfig"]
