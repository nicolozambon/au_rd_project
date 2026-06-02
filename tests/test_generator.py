"""Tests for the synthetic restaurant data generator."""

from collections import defaultdict
from datetime import timedelta
from statistics import mean

import pytest

from relpt_forecast.generator import generate
from relpt_forecast.generator.config import RestaurantConfig


@pytest.fixture(scope="module")
def data():
    """Generate data once for all tests in this module."""
    return generate()


# ── Table counts ────────────────────────────────────────────────


def test_table_counts(data):
    cfg = RestaurantConfig()
    assert data.count("region") == cfg.chain.num_regions
    assert data.count("restaurant") == cfg.chain.num_restaurants
    assert data.count("menu_item") == cfg.chain.num_menu_items
    assert data.count("daily_sales") > 100_000


def test_generation_speed():
    """Full generation must complete in under 10 seconds."""
    import time

    t0 = time.time()
    generate()
    assert time.time() - t0 < 10


# ── FK integrity ────────────────────────────────────────────────


def test_fk_integrity(data):
    """All FK references point to existing entities."""
    restaurant_pks = {r.pk for r in data.get_all("restaurant")}
    region_pks = {r.pk for r in data.get_all("region")}
    item_pks = {i.pk for i in data.get_all("menu_item")}

    for r in data.get_all("restaurant"):
        assert r.region_pk in region_pks

    for p in data.get_all("promotion"):
        assert p.restaurant_pk in restaurant_pks

    for sc in data.get_all("staff_change"):
        assert sc.restaurant_pk in restaurant_pks

    for ds in data.get_all("daily_sales"):
        assert ds.restaurant_pk in restaurant_pks
        assert ds.menu_item_pk in item_pks


# ── Signal verification ────────────────────────────────────────


def _daily_revenue(data) -> dict:
    """Aggregate per-restaurant per-date revenue."""
    rev = defaultdict(lambda: defaultdict(float))
    for s in data.get_all("daily_sales"):
        rev[s.restaurant_pk][s.date] += s.revenue
    return rev


def test_signal_trend(data):
    """Revenue should increase over time (5% annual trend)."""
    rev = _daily_revenue(data)
    for rest in data.get_all("restaurant")[:5]:
        days = sorted(rev[rest.pk].keys())
        if len(days) < 180:
            continue
        first90 = mean(rev[rest.pk][d] for d in days[:90])
        last90 = mean(rev[rest.pk][d] for d in days[-90:])
        assert last90 > first90, f"No upward trend for {rest.name}"


def test_signal_day_of_week(data):
    """Weekend revenue should exceed weekday revenue in aggregate."""
    weekday_revs = []
    weekend_revs = []
    rev = _daily_revenue(data)
    for rest_rev in rev.values():
        for d, r in rest_rev.items():
            if d.weekday() < 5:
                weekday_revs.append(r)
            else:
                weekend_revs.append(r)
    assert mean(weekend_revs) > mean(weekday_revs)


def test_signal_promotion(data):
    """Promoted days should have higher revenue than non-promoted days."""
    rev = _daily_revenue(data)
    promo_revs = []
    normal_revs = []

    for rest in data.get_all("restaurant"):
        promos = data.get_by_fk("promotion", "restaurant_pk", rest.pk)
        promo_days: set = set()
        for p in promos:
            d = p.start_date
            while d <= p.end_date:
                promo_days.add(d)
                d += timedelta(days=1)
        for d, r in rev[rest.pk].items():
            if d in promo_days:
                promo_revs.append(r)
            else:
                normal_revs.append(r)

    assert len(promo_revs) > 100, "Too few promo days for reliable test"
    ratio = mean(promo_revs) / mean(normal_revs)
    assert ratio > 1.05, f"Promo boost too weak: ratio={ratio:.3f}"


def test_signal_deterministic():
    """Same seed produces identical data."""
    d1 = generate(RestaurantConfig(seed=99))
    d2 = generate(RestaurantConfig(seed=99))

    sales1 = [(s.date, s.restaurant_pk, s.revenue) for s in d1.get_all("daily_sales")[:100]]
    sales2 = [(s.date, s.restaurant_pk, s.revenue) for s in d2.get_all("daily_sales")[:100]]
    assert sales1 == sales2
