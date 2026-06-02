"""LightGBM baseline with 3 feature tiers.

Tier A (4 features):  lag features only
Tier B (13 features): + rolling aggregates + calendar
Tier C (30 features): + relational features from FK paths

One LightGBM model per horizon. This is the "manual feature engineering"
baseline that RelPT-Forecast must match with zero features.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from enum import StrEnum
from typing import Any

import numpy as np

from relpt_forecast.generator.base import GeneratedData


class FeatureTier(StrEnum):
    A = "lags"
    B = "rolling"
    C = "relational"


class LightGBMForecaster:
    """LightGBM with configurable feature tiers."""

    def __init__(
        self,
        data: GeneratedData,
        tier: FeatureTier = FeatureTier.C,
    ) -> None:
        self.tier = tier
        self._data = data
        self._models: dict[int, Any] = {}  # horizon → trained model

        # Pre-compute daily revenue.
        self._daily_rev: dict[Any, dict[date, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for s in data.get_all("daily_sales"):
            self._daily_rev[s.restaurant_pk][s.date] += s.revenue

        # Pre-compute relational features (Tier C).
        if tier == FeatureTier.C:
            self._restaurant_features = self._build_restaurant_features()
            self._promo_index = self._build_promo_index()
            self._staff_counts = self._build_staff_counts()
            self._menu_stats = self._build_menu_stats()

    # ── Feature builders ────────────────────────────────────────

    def _build_restaurant_features(self) -> dict[Any, dict[str, float]]:
        """Static restaurant features for Tier C."""
        feats: dict[Any, dict[str, float]] = {}
        for r in self._data.get_all("restaurant"):
            region = self._data.get_by_pk("region", r.region_pk)
            feats[r.pk] = {
                "type_hash": hash(r.type) % 10,
                "capacity": float(r.capacity),
                "region_income": region.avg_income,
                "region_pop": float(region.population),
                "climate_hash": hash(region.climate) % 10,
            }
        return feats

    def _build_promo_index(self) -> dict[Any, list]:
        """Promotions indexed by restaurant for date-range lookup."""
        idx: dict[Any, list] = defaultdict(list)
        for p in self._data.get_all("promotion"):
            idx[p.restaurant_pk].append(p)
        return dict(idx)

    def _build_staff_counts(self) -> dict[Any, dict[date, int]]:
        """Active staff count per restaurant per date (from StaffAssignment)."""
        counts: dict[Any, dict[date, int]] = defaultdict(dict)
        assignments = self._data.get_all("staff_assignment")
        if not assignments:
            return dict(counts)
        # Group by restaurant.
        by_rest: dict[Any, list] = defaultdict(list)
        for a in assignments:
            by_rest[a.restaurant_pk].append(a)
        # For each restaurant, count active assignments over time.
        for rpk, assigns in by_rest.items():
            # Collect all dates where assignments start/end.
            events: list[tuple[date, int]] = []
            for a in assigns:
                events.append((a.start_date, +1))
                if a.end_date is not None:
                    events.append((a.end_date, -1))
            events.sort()
            running = 0
            for d, delta in events:
                running += delta
                running = max(0, running)
                counts[rpk][d] = running
        return dict(counts)

    def _build_menu_stats(self) -> dict[str, float]:
        """Global menu stats for Tier C features."""
        items = self._data.get_all("menu_item")
        if not items:
            return {"avg_price": 0, "avg_margin": 0}
        prices = [i.base_price for i in items]
        margins = [i.base_price - i.cost for i in items]
        return {"avg_price": np.mean(prices), "avg_margin": np.mean(margins)}

    def _get_staff_count(self, rpk: Any, d: date) -> int:
        timeline = self._staff_counts.get(rpk, {})
        count = 0
        for cd, c in sorted(timeline.items()):
            if cd <= d:
                count = c
        return count

    def _has_active_promo(self, rpk: Any, d: date) -> tuple[bool, float]:
        promos = self._promo_index.get(rpk, [])
        for p in promos:
            if p.start_date <= d <= p.end_date:
                return True, p.discount_pct
        return False, 0.0

    # ── Feature extraction ──────────────────────────────────────

    def extract_features(
        self,
        rpk: Any,
        origin: date,
    ) -> list[float]:
        """Extract features for one (restaurant, origin) sample."""
        rev = self._daily_rev.get(rpk, {})
        feats: list[float] = []

        # ── Tier A: lag features (4) ────────────────────────────
        for lag in [1, 7, 14, 28]:
            feats.append(rev.get(origin - timedelta(days=lag), 0.0))

        if self.tier == FeatureTier.A:
            return feats

        # ── Tier B: + rolling + calendar (9 more → 13 total) ───
        # Rolling mean/std over 7, 14, 28 days.
        for window in [7, 14, 28]:
            vals = [
                rev.get(origin - timedelta(days=d), 0.0)
                for d in range(1, window + 1)
            ]
            feats.append(np.mean(vals) if vals else 0.0)
            feats.append(np.std(vals) if vals else 0.0)

        # Trend: mean(last 7) - mean(days 22-28).
        recent = np.mean([rev.get(origin - timedelta(days=d), 0.0) for d in range(1, 8)])
        older = np.mean([rev.get(origin - timedelta(days=d), 0.0) for d in range(22, 29)])
        feats.append(recent - older)

        # Calendar.
        feats.append(float(origin.weekday()))
        feats.append(float(origin.month))

        if self.tier == FeatureTier.B:
            return feats

        # ── Tier C: + relational (17 more → 30 total) ──────────
        rf = self._restaurant_features.get(rpk, {})
        feats.append(rf.get("type_hash", 0))
        feats.append(rf.get("capacity", 0))
        feats.append(rf.get("region_income", 0))
        feats.append(rf.get("region_pop", 0))
        feats.append(rf.get("climate_hash", 0))

        # Active promotion.
        has_promo, discount = self._has_active_promo(rpk, origin)
        feats.append(float(has_promo))
        feats.append(discount)

        # Promotions in PAST 7/14/28 days (fixed: was leaking future promos).
        for lookback in [7, 14, 28]:
            count = sum(
                1 for d in range(1, lookback + 1)
                if self._has_active_promo(rpk, origin - timedelta(days=d))[0]
            )
            feats.append(float(count))

        # Staff count.
        feats.append(float(self._get_staff_count(rpk, origin)))

        # Expected staff - actual (deficit).
        rest = self._data.get_by_pk("restaurant", rpk)
        expected = max(1, rest.capacity // 15) * 6
        actual = self._get_staff_count(rpk, origin)
        feats.append(float(max(0, expected - actual)))

        # Menu stats.
        feats.append(self._menu_stats["avg_price"])
        feats.append(self._menu_stats["avg_margin"])

        # Recent item diversity (distinct items in last 7 days).
        recent_items = set()
        for ds in self._data.get_by_fk("daily_sales", "restaurant_pk", rpk):
            if origin - timedelta(days=7) <= ds.date < origin:
                recent_items.add(ds.menu_item_pk)
        feats.append(float(len(recent_items)))

        # Revenue per item (recent).
        feats.append(
            recent / max(len(recent_items), 1) if recent_items else 0.0
        )

        return feats

    # ── Train + Predict ─────────────────────────────────────────

    def fit(
        self,
        restaurants: list,
        origins: list[date],
        horizons: list[int],
    ) -> None:
        """Train one LightGBM model per horizon."""
        import lightgbm as lgb

        # Build feature matrix + targets.
        X_rows = []
        Y_cols: dict[int, list[float]] = {h: [] for h in horizons}

        for rest in restaurants:
            rev = self._daily_rev.get(rest.pk, {})
            for origin in origins:
                feats = self.extract_features(rest.pk, origin)
                X_rows.append(feats)
                for h in horizons:
                    Y_cols[h].append(rev.get(origin + timedelta(days=h), 0.0))

        X = np.array(X_rows, dtype=np.float32)
        print(f"    LightGBM {self.tier}: X={X.shape}, ", end="", flush=True)

        for h in horizons:
            y = np.array(Y_cols[h], dtype=np.float32)
            model = lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                verbose=-1,
            )
            model.fit(X, y)
            self._models[h] = model
        print("trained")

    def predict(
        self,
        restaurant_pk: Any,
        origin: date,
        horizons: list[int],
    ) -> list[float]:
        feats = np.array([self.extract_features(restaurant_pk, origin)], dtype=np.float32)
        return [float(self._models[h].predict(feats)[0]) for h in horizons]

    def evaluate(
        self,
        restaurants: list,
        origins: list[date],
        horizons: list[int],
    ) -> dict[str, float]:
        """Evaluate on test set."""
        all_preds = []
        all_targets = []

        for rest in restaurants:
            rev = self._daily_rev.get(rest.pk, {})
            for origin in origins:
                pred = self.predict(rest.pk, origin, horizons)
                target = [rev.get(origin + timedelta(days=h), 0.0) for h in horizons]
                all_preds.append(pred)
                all_targets.append(target)

        preds = np.array(all_preds)
        targets = np.array(all_targets)

        results: dict[str, float] = {}
        for i, h in enumerate(horizons):
            mae = np.abs(preds[:, i] - targets[:, i]).mean()
            results[f"mae_h{h}"] = float(mae)
        results["mae_overall"] = float(np.abs(preds - targets).mean())
        return results
