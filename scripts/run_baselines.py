"""Run all baselines and produce comparison table."""

from __future__ import annotations

import time

from relpt_forecast.baselines.lightgbm_forecast import FeatureTier, LightGBMForecaster
from relpt_forecast.baselines.naive import NaiveForecaster
from relpt_forecast.generator import generate
from relpt_forecast.generator.config import RestaurantConfig
from relpt_forecast.pipeline.splits import forecast_origins, get_split_dates
from relpt_forecast.pipeline.temporal_windower import WindowConfig

HORIZONS = [1, 7, 14, 28]


def run_baselines(data_cfg: RestaurantConfig | None = None) -> None:
    data_cfg = data_cfg or RestaurantConfig()

    print("Generating data...", end=" ", flush=True)
    t0 = time.time()
    data = generate(data_cfg)
    print(f"done ({time.time() - t0:.1f}s)")

    splits = get_split_dates(data_cfg.temporal)
    wc = WindowConfig()
    restaurants = data.get_all("restaurant")

    train_origins = forecast_origins(
        splits["train"][0], splits["train"][1], wc.lookback_days, HORIZONS,
    )
    test_origins = forecast_origins(
        splits["test"][0], splits["test"][1], wc.lookback_days, HORIZONS,
    )
    print(f"Train origins: {len(train_origins)}, Test origins: {len(test_origins)}")
    print(f"Restaurants: {len(restaurants)}")
    print()

    results: dict[str, dict[str, float]] = {}

    # ── Naive ───────────────────────────────────────────────────
    print("=== Naive (repeat last week) ===")
    naive = NaiveForecaster(data)
    r = naive.evaluate(data, restaurants, test_origins, HORIZONS)
    results["Naive"] = r
    _print_result(r)

    # ── LightGBM tiers ──────────────────────────────────────────
    for tier in [FeatureTier.A, FeatureTier.B, FeatureTier.C]:
        print(f"\n=== LightGBM Tier {tier.name} ({tier.value}) ===")
        t0 = time.time()
        lgbm = LightGBMForecaster(data, tier=tier)
        lgbm.fit(restaurants, train_origins, HORIZONS)
        r = lgbm.evaluate(restaurants, test_origins, HORIZONS)
        results[f"LightGBM-{tier.name}"] = r
        print(f"  time: {time.time() - t0:.1f}s")
        _print_result(r)

    # ── Summary table ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"{'Model':<20} {'h=1':>8} {'h=7':>8} {'h=14':>8} {'h=28':>8} {'overall':>8}")
    print("-" * 70)
    for name, r in results.items():
        print(
            f"{name:<20} "
            f"{r['mae_h1']:>8.1f} "
            f"{r['mae_h7']:>8.1f} "
            f"{r['mae_h14']:>8.1f} "
            f"{r['mae_h28']:>8.1f} "
            f"{r['mae_overall']:>8.1f}"
        )

    # Add RelPT-Forecast result if available.
    print(f"{'RelPT-F (from log)':20} {'126.0':>8} {'119.1':>8} {'112.8':>8} {'113.4':>8} {'117.8':>8}")
    print("=" * 70)

    # ── MASE (relative to Naive) ────────────────────────────────
    naive_mae = results["Naive"]["mae_overall"]
    print(f"\nMASE (vs Naive overall={naive_mae:.1f}):")
    for name, r in results.items():
        mase = r["mae_overall"] / naive_mae if naive_mae > 0 else float("inf")
        print(f"  {name:<20} MASE={mase:.3f}")
    relpt_mase = 117.8 / naive_mae if naive_mae > 0 else float("inf")
    print(f"  {'RelPT-F (from log)':<20} MASE={relpt_mase:.3f}")


def _print_result(r: dict[str, float]) -> None:
    for k, v in r.items():
        print(f"  {k}: {v:.1f}")


if __name__ == "__main__":
    run_baselines()
