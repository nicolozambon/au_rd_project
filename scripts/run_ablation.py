"""M5 Experiment 2: Ablation study.

Runs RelPT-Forecast with one component removed at a time to measure
the contribution of each path type and architectural choice.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from run_experiment import TrainConfig, run  # noqa: E402
from relpt_forecast.generator.config import RestaurantConfig  # noqa: E402

ABLATION_VARIANTS: dict[str, dict] = {
    "full": {},
    "w/o daily_sales": {"exclude_dst_types": {"daily_sales"}},
    "w/o menu_item": {"exclude_dst_types": {"menu_item"}},
    "w/o promotion": {"exclude_dst_types": {"promotion"}},
    "w/o staff_change": {"exclude_dst_types": {"staff_change"}},
    "w/o static (region)": {"exclude_dst_types": {"region"}},
    "w/o temporal windowing": {"collapse_windows": True},
}


def run_ablation() -> None:
    data_cfg = RestaurantConfig()
    results: dict[str, dict[str, float]] = {}

    for name, overrides in ABLATION_VARIANTS.items():
        print(f"\n{'='*60}")
        print(f"ABLATION: {name}")
        print(f"{'='*60}")

        train_cfg = TrainConfig(**overrides)
        r = run(data_cfg=data_cfg, train_cfg=train_cfg)
        results[name] = r

    # ── Summary table ───────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"{'Variant':<30} {'h=1':>8} {'h=7':>8} {'h=14':>8} {'h=28':>8} {'overall':>8}")
    print("-" * 70)
    for name, r in results.items():
        print(
            f"{name:<30} "
            f"{r['mae_h1']:>8.1f} "
            f"{r['mae_h7']:>8.1f} "
            f"{r['mae_h14']:>8.1f} "
            f"{r['mae_h28']:>8.1f} "
            f"{r['mae_overall']:>8.1f}"
        )
    print("=" * 70)

    # ── Delta from full ─────────────────────────────────────
    if "full" in results:
        full_mae = results["full"]["mae_overall"]
        print(f"\nDelta from full (overall MAE={full_mae:.1f}):")
        for name, r in results.items():
            if name == "full":
                continue
            delta = r["mae_overall"] - full_mae
            pct = (delta / full_mae) * 100
            marker = "↑ WORSE" if delta > 0 else "↓ better"
            print(f"  {name:<30} Δ={delta:+.1f} ({pct:+.1f}%) {marker}")


if __name__ == "__main__":
    run_ablation()
