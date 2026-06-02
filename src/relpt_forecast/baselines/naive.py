"""Naive baseline: repeat same day from previous week(s).

For horizon h, predicts revenue(t-7) for h=1..7, revenue(t-14) for h=8..14, etc.
More precisely: predict the revenue from exactly h days ago (seasonal naive).
This is the MASE denominator — all models are compared against this.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import numpy as np

from relpt_forecast.generator.base import GeneratedData


class NaiveForecaster:
    """Seasonal naive: predict revenue from 7 days ago (same weekday)."""

    def __init__(self, data: GeneratedData) -> None:
        self._daily_rev: dict[Any, dict[date, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for s in data.get_all("daily_sales"):
            self._daily_rev[s.restaurant_pk][s.date] += s.revenue

    def predict(
        self,
        restaurant_pk: Any,
        origin: date,
        horizons: list[int],
    ) -> list[float]:
        """Predict by repeating revenue from 7 days before target."""
        rev = self._daily_rev.get(restaurant_pk, {})
        preds = []
        for h in horizons:
            target_date = origin + timedelta(days=h)
            # Same weekday last week.
            lookback_date = target_date - timedelta(days=7)
            preds.append(rev.get(lookback_date, 0.0))
        return preds

    def evaluate(
        self,
        data: GeneratedData,
        restaurants: list,
        origins: list[date],
        horizons: list[int],
    ) -> dict[str, float]:
        """Evaluate on test set. Returns per-horizon MAE + overall."""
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
