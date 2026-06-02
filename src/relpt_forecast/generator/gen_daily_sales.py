"""Generate DailySales with embedded multi-hop relational signals.

Revenue for restaurant *r* on date *d* is a product of multiplicative factors:

    revenue(r, d) = base(r)
                  × trend(d)                     — Tier 1 (flat TS)
                  × dow(d)                       — Tier 1
                  × monthly_season(d)            — Tier 1
                  × type_season(r, d)            — Tier 2 (1-hop: restaurant.type)
                  × regional_income(r)           — Tier 2 (1-hop: restaurant→region)
                  × promo_boost(r, d)            — Tier 3A (2-hop: restaurant←promotion→campaign)
                  × supplier_reliability(r, d)   — Tier 3B (3-hop: daily_sales→menu_item→supplier)
                  × category_trend(r, d)         — Tier 3C (3-hop: daily_sales→menu_item→category)
                  × staff_skill(r, d)            — Tier 3D (2-hop: restaurant←staff_assignment→employee)
                  × noise(r, d)                  — irreducible

Tier 3 signals require following 2-3 hop FK paths — this is where
path-centric tokenization should outperform node sampling.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import TYPE_CHECKING

from relpt_forecast.generator.base import EntityGenerator, GeneratedData
from relpt_forecast.generator.registry import register
from relpt_forecast.models.daily_sales import DailySales
from relpt_forecast.models.enums import (
    EmployeeSkill,
    RestaurantType,
    SupplierReliability,
)

if TYPE_CHECKING:
    from relpt_forecast.generator.config import SignalConfig
    from relpt_forecast.generator.random import SeededRandom

# ── Day-of-week multipliers (Monday=0 … Sunday=6) ──────────────
_DOW_BASE = [0.85, 0.85, 0.90, 0.95, 1.15, 1.20, 1.10]

# ── Type-specific monthly seasonality (Jan=1 … Dec=12) ─────────
_TYPE_MONTHLY: dict[str, list[float]] = {
    RestaurantType.FAST_FOOD: [
        -0.05, -0.03, 0.00, 0.02, 0.05, 0.08,
         0.10,  0.10, 0.05, 0.00, -0.03, 0.02,
    ],
    RestaurantType.CASUAL: [
        -0.08, -0.05, 0.00, 0.05, 0.10, 0.15,
         0.15,  0.12, 0.05, 0.00, -0.05, 0.10,
    ],
    RestaurantType.FINE_DINING: [
        -0.05, 0.15, -0.05, 0.00, 0.05, -0.05,
        -0.10, -0.10, 0.00, 0.05, 0.10, 0.30,
    ],
}

# ── Supplier reliability → availability multiplier ──────────────
_RELIABILITY_MULT = {
    SupplierReliability.EXCELLENT: 1.0,
    SupplierReliability.GOOD: 0.95,
    SupplierReliability.FAIR: 0.85,
    SupplierReliability.POOR: 0.70,
}

# ── Employee skill → revenue multiplier ─────────────────────────
_SKILL_MULT = {
    EmployeeSkill.JUNIOR: 0.90,
    EmployeeSkill.MID: 1.00,
    EmployeeSkill.SENIOR: 1.10,
}


class _SignalEngine:
    """Computes all multiplicative factors for a single restaurant."""

    def __init__(self, restaurant, region, signal, data, global_start):
        self.r = restaurant
        self.region = region
        self.s = signal
        self.global_start = global_start
        self._data = data

        # Pre-compute menu item → supplier reliability.
        self._item_supplier_reliability: dict = {}
        for mi in data.get_all("menu_item"):
            supplier = data.get_by_pk("supplier", mi.primary_supplier_pk)
            self._item_supplier_reliability[mi.pk] = _RELIABILITY_MULT.get(
                supplier.reliability, 1.0
            )

        # Pre-compute menu item → category trending.
        self._item_category_trending: dict = {}
        for mi in data.get_all("menu_item"):
            cat = data.get_by_pk("category", mi.category_pk)
            self._item_category_trending[mi.pk] = cat.is_trending

        # Pre-compute staff assignments for this restaurant.
        self._staff_assignments = data.get_by_fk(
            "staff_assignment", "restaurant_pk", restaurant.pk
        )

    # ── Tier 1 signals ──────────────────────────────────────────

    def base(self) -> float:
        return self.r.capacity * self.s.base_revenue_per_seat

    def trend(self, d: date) -> float:
        years = (d - self.global_start).days / 365.0
        return 1.0 + self.s.trend_annual_pct * years

    def dow(self, d: date) -> float:
        raw = _DOW_BASE[d.weekday()]
        return 1.0 + self.s.dow_amplitude * (raw - 1.0)

    def monthly_season(self, d: date) -> float:
        angle = 2 * math.pi * (d.month - 6) / 12
        return 1.0 + self.s.seasonality_amplitude * math.sin(angle)

    # ── Tier 2 signals (1-hop) ──────────────────────────────────

    def type_season(self, d: date) -> float:
        monthly = _TYPE_MONTHLY[self.r.type]
        deviation = monthly[d.month - 1]
        return 1.0 + self.s.type_seasonality_amplitude * deviation

    def regional_income(self) -> float:
        mean_income = 37.0
        z = (self.region.avg_income - mean_income) / 10.0
        return 1.0 + self.s.regional_income_effect * z

    # ── Tier 3A: Promotion × Campaign (2-hop) ──────────────────

    def promo_boost(self, d: date) -> float:
        promos = self._data.get_by_fk("promotion", "restaurant_pk", self.r.pk)
        total_boost = 0.0
        for p in promos:
            if p.start_date <= d <= p.end_date:
                # 3-hop signal: campaign.reach_multiplier amplifies the promo.
                campaign = self._data.get_by_pk("campaign", p.campaign_pk)
                boost = (p.discount_pct / 100.0) * campaign.reach_multiplier
                total_boost += boost
        if total_boost == 0.0:
            return 1.0
        return 1.0 + self.s.promotion_effect * min(total_boost, 2.0)

    # ── Tier 3B: Supplier reliability (3-hop via menu_item) ─────

    def supplier_factor_for_item(self, item_pk) -> float:
        """3-hop: DailySales → MenuItem → Supplier → reliability."""
        reliability_mult = self._item_supplier_reliability.get(item_pk, 1.0)
        if reliability_mult >= 1.0:
            return 1.0
        # Poor suppliers reduce sales of their items.
        return 1.0 + self.s.staffing_effect * (reliability_mult - 1.0)

    # ── Tier 3C: Category trend (3-hop via menu_item) ───────────

    def category_trend_for_item(self, item_pk) -> float:
        """3-hop: DailySales → MenuItem → Category → is_trending."""
        is_trending = self._item_category_trending.get(item_pk, False)
        if is_trending:
            return 1.0 + self.s.menu_mix_effect * 1.5  # trending items sell 15% more
        return 1.0

    # ── Tier 3D: Staff skill (2-hop) ────────────────────────────

    def staff_skill_factor(self, d: date) -> float:
        """2-hop: Restaurant ← StaffAssignment → Employee → skill_level."""
        active = [
            a for a in self._staff_assignments
            if a.start_date <= d and (a.end_date is None or a.end_date >= d)
        ]
        if not active:
            return 0.85  # no staff = bad

        # Average skill multiplier of active staff.
        skill_sum = 0.0
        for a in active:
            emp = self._data.get_by_pk("employee", a.employee_pk)
            skill_sum += _SKILL_MULT.get(emp.skill_level, 1.0)
        avg_skill = skill_sum / len(active)
        return avg_skill

    def daily_revenue(self, d: date, rng: SeededRandom) -> float:
        rev = self.base()
        rev *= self.trend(d)
        rev *= self.dow(d)
        rev *= self.monthly_season(d)
        rev *= self.type_season(d)
        rev *= self.regional_income()
        rev *= self.promo_boost(d)
        rev *= self.staff_skill_factor(d)
        noise = math.exp(rng.gauss(0, self.s.noise_std))
        rev *= noise
        return max(0.0, rev)


def _allocate_items(
    total_revenue: float,
    items: list,
    rng: SeededRandom,
    signal: SignalConfig,
    engine: _SignalEngine,
) -> list[tuple]:
    """Distribute revenue across menu items with 3-hop signals."""
    if not items:
        return []

    # Weights: margin + supplier reliability + category trend.
    weights = []
    for it in items:
        margin = max(0.5, it.base_price - it.cost)
        supplier_mult = engine.supplier_factor_for_item(it.pk)
        category_mult = engine.category_trend_for_item(it.pk)
        w = margin * supplier_mult * category_mult
        weights.append(max(0.1, w))

    total_w = sum(weights)
    probs = [w / total_w for w in weights]

    n_items = min(len(items), rng.randint(3, 8))
    selected = []
    for _ in range(n_items):
        idx = rng.weighted_index(probs)
        selected.append(idx)

    result = []
    remaining = total_revenue
    for i, idx in enumerate(selected):
        item = items[idx]
        if i == len(selected) - 1:
            item_rev = remaining
        else:
            share = probs[idx] / sum(probs[j] for j in selected[i:])
            item_rev = remaining * share * (0.8 + rng.random() * 0.4)
            item_rev = min(item_rev, remaining)
        qty = max(1, round(item_rev / item.base_price))
        item_rev = round(qty * item.base_price, 2)
        remaining -= item_rev
        remaining = max(0, remaining)
        result.append((item, qty, item_rev))
    return result


@register
class DailySalesGenerator(EntityGenerator):
    table_name = "daily_sales"
    depends_on = ("restaurant", "menu_item", "promotion", "staff_assignment",
                  "campaign", "supplier", "category", "employee")

    def generate(self, data: GeneratedData) -> None:
        restaurants = data.get_all("restaurant")
        items = data.get_all("menu_item")
        start = self.config.temporal.start_date
        end = self.config.temporal.end_date
        n_days = (end - start).days + 1

        for rest in restaurants:
            region = data.get_by_pk("region", rest.region_pk)
            engine = _SignalEngine(
                restaurant=rest, region=region, signal=self.config.signal,
                data=data, global_start=start,
            )
            rest_rng = self.rng.fork(str(rest.pk))
            open_date = max(rest.opening_date, start)

            for day_offset in range(n_days):
                d = start + timedelta(days=day_offset)
                if d < open_date:
                    continue

                total_rev = engine.daily_revenue(d, rest_rng)
                if total_rev < 1.0:
                    continue

                allocations = _allocate_items(
                    total_rev, items, rest_rng, self.config.signal, engine,
                )
                for item, qty, rev in allocations:
                    data.add("daily_sales", DailySales(
                        pk=rest_rng.uuid(),
                        restaurant_pk=rest.pk,
                        menu_item_pk=item.pk,
                        date=d,
                        quantity=qty,
                        revenue=round(rev, 2),
                    ))
