"""Explainability analysis for RelPT-Forecast.

Analyzes WHICH FK paths and WHICH temporal windows the model relies on
for its predictions. Uses path occlusion (zero out one path at a time)
and gradient attribution.

Outputs:
- Path importance heatmap (path × horizon)
- Window importance by horizon
- Promotion detection analysis
- Per-sample attribution example
"""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, "src")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import torch

from relpt_forecast.generator import generate
from relpt_forecast.generator.config import RestaurantConfig
from relpt_forecast.model.relpt_forecast import RelPTForecast
from relpt_forecast.pipeline.forecast_dataset import ForecastDataset
from relpt_forecast.pipeline.schema import enumerate_restaurant_paths
from relpt_forecast.pipeline.splits import forecast_origins, get_split_dates

OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 7, 14, 28]


def load_model_and_data():
    """Train a small model for analysis (or load cached)."""
    data = generate()
    paths, _ = enumerate_restaurant_paths()
    cfg = RestaurantConfig()
    splits = get_split_dates(cfg.temporal)

    restaurants = data.get_all("restaurant")[:10]  # 10 restaurants for speed
    test_origins = forecast_origins(
        splits["test"][0], splits["test"][1], 28, HORIZONS,
    )
    train_origins = forecast_origins(
        splits["train"][0], splits["train"][1], 28, HORIZONS,
    )

    train_ds = ForecastDataset(data, paths, restaurants, train_origins, HORIZONS)
    test_ds = ForecastDataset(
        data, paths, restaurants, test_origins, HORIZONS,
        target_stats=train_ds.target_stats,
    )

    sample = train_ds.collate([0])
    feat_dim = sample["raw_features"].shape[-1]
    num_paths = max(p.path_id for p in paths) + 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = RelPTForecast(feat_dim=feat_dim, channels=128, num_paths=num_paths).to(device)

    # Quick training (10 epochs) for analysis.
    from torch.utils.data import DataLoader
    loader = DataLoader(train_ds, batch_size=256, collate_fn=train_ds.collate, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    print("Training model for explainability analysis (10 epochs)...")
    model.train()
    for epoch in range(10):
        total_loss = 0
        for batch in loader:
            for k in ("path_ids", "hop_depths", "times", "window_ids",
                       "has_dest", "targets", "raw_features", "feat_mask",
                       "target_mu", "target_std", "dest_type_codes"):
                if k in batch and isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)
            pred = model(batch)
            loss = torch.nn.functional.smooth_l1_loss(pred, batch["targets"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"  epoch {epoch+1}: loss={total_loss/len(loader):.4f}")

    model.cpu()  # move back for analysis (avoid device mismatches)

    return model, test_ds, paths, data, restaurants


# ═══════════════════════════════════════════════════════════════
# 1. Path Occlusion Analysis
# ═══════════════════════════════════════════════════════════════

def path_occlusion(model, test_ds, paths):
    """For each path type, zero it out and measure prediction change."""
    model.eval()

    # Get baseline predictions.
    n_samples = min(200, len(test_ds))
    indices = list(range(n_samples))
    batch = test_ds.collate(indices)

    with torch.no_grad():
        baseline_pred = model(batch).numpy()  # [N, H]

    # Get path info: which slots belong to which path.
    path_ids = batch["path_ids"].numpy()  # [N, P]
    P = path_ids.shape[1]

    # Unique path IDs.
    unique_pids = sorted(set(path_ids[0].tolist()))
    path_names = {p.path_id: p.name for p in paths}

    # For each path type, zero out its features and measure delta.
    importance = {}  # path_name → [delta_h1, delta_h7, delta_h14, delta_h28]

    for pid in unique_pids:
        # Create modified batch: zero out features for this path.
        mod_batch = {k: v.clone() if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

        mask = (path_ids == pid)  # [N, P]
        for b in range(n_samples):
            for p in range(P):
                if mask[b, p]:
                    mod_batch["raw_features"][b, p, :, :] = 0.0
                    mod_batch["feat_mask"][b, p, :] = False
                    mod_batch["has_dest"][b, p] = False

        with torch.no_grad():
            occluded_pred = model(mod_batch).numpy()

        # Denormalize predictions.
        mu = batch["target_mu"].numpy()[:, None]
        std = batch["target_std"].numpy()[:, None]
        base_real = baseline_pred * std + mu
        occ_real = occluded_pred * std + mu

        # Mean absolute change per horizon.
        delta = np.abs(base_real - occ_real).mean(axis=0)  # [H]
        name = path_names.get(pid, f"path_{pid}")
        importance[name] = delta

    return importance


def plot_path_importance(importance):
    """Heatmap of path importance per horizon (log-scale colors)."""
    names = list(importance.keys())
    data = np.array([importance[n] for n in names])  # [P, H]

    fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.4)))

    # Use SymLogNorm so that small values (3-9) are visually
    # distinguishable from zero, despite "self" dominating at 200-300.
    norm = mcolors.SymLogNorm(linthresh=1.0, linscale=0.5, vmin=0, vmax=data.max())
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", norm=norm)

    ax.set_xticks(range(4))
    ax.set_xticklabels([f"h={h}" for h in HORIZONS])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)

    # Add values; use white text on dark cells.
    for i in range(len(names)):
        for j in range(4):
            v = data[i, j]
            color = "white" if v > 50 else "black"
            ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                    fontsize=7, color=color)

    ax.set_xlabel("Forecast Horizon")
    ax.set_title("Path Importance (MAE change when path is occluded)")
    plt.colorbar(im, ax=ax, label="Δ MAE")

    fig.tight_layout()
    fig.savefig(OUT / "path_importance.pdf", bbox_inches="tight")
    print(f"  ✓ {OUT}/path_importance.pdf")
    plt.close()


# ═══════════════════════════════════════════════════════════════
# 2. Window Importance Analysis
# ═══════════════════════════════════════════════════════════════

def window_importance(model, test_ds):
    """Which temporal windows matter most per horizon?"""
    model.eval()

    n_samples = min(200, len(test_ds))
    indices = list(range(n_samples))
    batch = test_ds.collate(indices)

    with torch.no_grad():
        baseline_pred = model(batch).numpy()

    window_ids = batch["window_ids"].numpy()  # [N, P]
    P = window_ids.shape[1]

    # For each window index (0=recent, 1, 2, 3=oldest), occlude.
    window_deltas = {}
    for w in range(4):
        mod_batch = {k: v.clone() if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

        mask = (window_ids == w)
        for b in range(n_samples):
            for p in range(P):
                if mask[b, p]:
                    mod_batch["raw_features"][b, p, :, :] = 0.0
                    mod_batch["feat_mask"][b, p, :] = False
                    mod_batch["has_dest"][b, p] = False

        with torch.no_grad():
            occ_pred = model(mod_batch).numpy()

        mu = batch["target_mu"].numpy()[:, None]
        std = batch["target_std"].numpy()[:, None]
        delta = np.abs((baseline_pred - occ_pred) * std).mean(axis=0)
        window_deltas[w] = delta

    return window_deltas


def plot_window_importance(window_deltas):
    """Bar chart of window importance per horizon."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
    window_names = ["Week 0\n(most recent)", "Week 1", "Week 2", "Week 3\n(oldest)"]
    colors = ["#d73027", "#fc8d59", "#fee08b", "#91bfdb"]

    for hi, (ax, h) in enumerate(zip(axes, HORIZONS)):
        vals = [window_deltas[w][hi] for w in range(4)]
        ax.bar(range(4), vals, color=colors)
        ax.set_xticks(range(4))
        ax.set_xticklabels(window_names, fontsize=7)
        ax.set_title(f"h={h}")
        if hi == 0:
            ax.set_ylabel("Δ MAE when occluded")

    fig.suptitle("Window Importance: Which Temporal Windows Matter?", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "window_importance.pdf", bbox_inches="tight")
    print(f"  ✓ {OUT}/window_importance.pdf")
    plt.close()


# ═══════════════════════════════════════════════════════════════
# 3. Promotion Detection Analysis
# ═══════════════════════════════════════════════════════════════

def promotion_analysis(model, test_ds, data, restaurants):
    """Does the model predict higher revenue during promotions?"""
    model.eval()

    n_samples = min(500, len(test_ds))
    indices = list(range(n_samples))
    batch = test_ds.collate(indices)

    with torch.no_grad():
        pred_z = model(batch)

    mu = batch["target_mu"].unsqueeze(-1)
    std = batch["target_std"].unsqueeze(-1)
    pred_real = (pred_z * std + mu).numpy()  # [N, H]
    target_real = (batch["targets"] * std + mu).numpy()

    # Classify samples as promo/non-promo based on whether the restaurant
    # had an active promotion near the forecast origin.
    # Use h=1 prediction for analysis.
    promo_preds = []
    non_promo_preds = []
    promo_actuals = []
    non_promo_actuals = []

    # Reconstruct which restaurant/origin each sample corresponds to.
    rest_list = restaurants
    origins = forecast_origins(
        get_split_dates(RestaurantConfig().temporal)["test"][0],
        get_split_dates(RestaurantConfig().temporal)["test"][1],
        28, HORIZONS,
    )
    N_o = len(origins)

    for i in range(n_samples):
        ri = i // N_o
        oi = i % N_o
        if ri >= len(rest_list) or oi >= len(origins):
            continue
        rest = rest_list[ri]
        origin = origins[oi]

        promos = data.get_by_fk("promotion", "restaurant_pk", rest.pk)
        is_promo = any(p.start_date <= origin <= p.end_date for p in promos)

        if is_promo:
            promo_preds.append(pred_real[i, 0])
            promo_actuals.append(target_real[i, 0])
        else:
            non_promo_preds.append(pred_real[i, 0])
            non_promo_actuals.append(target_real[i, 0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Box plot of predictions.
    bp = ax1.boxplot(
        [non_promo_preds, promo_preds],
        labels=["No Promotion", "Active Promotion"],
        patch_artist=True,
    )
    bp["boxes"][0].set_facecolor("#91bfdb")
    bp["boxes"][1].set_facecolor("#fc8d59")
    ax1.set_ylabel("Predicted Revenue (h=1)")
    ax1.set_title("Model Predictions: Promo vs Non-Promo")

    # Box plot of actuals (for reference).
    bp2 = ax2.boxplot(
        [non_promo_actuals, promo_actuals],
        labels=["No Promotion", "Active Promotion"],
        patch_artist=True,
    )
    bp2["boxes"][0].set_facecolor("#91bfdb")
    bp2["boxes"][1].set_facecolor("#fc8d59")
    ax2.set_ylabel("Actual Revenue (h=1)")
    ax2.set_title("Actual Revenue: Promo vs Non-Promo")

    promo_pred_mean = np.mean(promo_preds) if promo_preds else 0
    non_promo_pred_mean = np.mean(non_promo_preds) if non_promo_preds else 0
    promo_actual_mean = np.mean(promo_actuals) if promo_actuals else 0
    non_promo_actual_mean = np.mean(non_promo_actuals) if non_promo_actuals else 0

    print(f"  Promotion detection:")
    print(f"    Predicted: promo={promo_pred_mean:.0f} vs non-promo={non_promo_pred_mean:.0f} "
          f"(ratio={promo_pred_mean/max(non_promo_pred_mean,1):.3f})")
    print(f"    Actual:    promo={promo_actual_mean:.0f} vs non-promo={non_promo_actual_mean:.0f} "
          f"(ratio={promo_actual_mean/max(non_promo_actual_mean,1):.3f})")

    fig.suptitle("Does the Model Detect Promotions?", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "promotion_detection.pdf", bbox_inches="tight")
    print(f"  ✓ {OUT}/promotion_detection.pdf")
    plt.close()


# ═══════════════════════════════════════════════════════════════
# 4. Gradient Attribution
# ═══════════════════════════════════════════════════════════════

def gradient_attribution(model, test_ds, paths):
    """Which tokens have the largest gradient w.r.t. the output?"""
    model.eval()

    batch = test_ds.collate(list(range(min(50, len(test_ds)))))
    batch["raw_features"].requires_grad_(True)

    pred = model(batch)
    # Compute gradient of h=1 prediction w.r.t. raw features.
    pred[:, 0].sum().backward()

    grads = batch["raw_features"].grad.abs().sum(dim=-1).sum(dim=-1)  # [N, P]
    mean_grads = grads.mean(dim=0).numpy()  # [P]

    path_ids = batch["path_ids"][0].numpy()
    window_ids = batch["window_ids"][0].numpy()
    path_names = {p.path_id: p.name for p in paths}

    # Build token labels.
    labels = []
    grad_vals = []
    for s in range(len(mean_grads)):
        pid = path_ids[s]
        wid = window_ids[s]
        name = path_names.get(pid, f"p{pid}")
        if wid >= 0:
            name = f"{name}\nw{wid}"
        labels.append(name)
        grad_vals.append(mean_grads[s])

    # Sort by gradient magnitude.
    sorted_idx = np.argsort(grad_vals)[::-1][:20]  # top 20
    top_labels = [labels[i] for i in sorted_idx]
    top_vals = [grad_vals[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(range(len(top_labels)), top_vals[::-1], color="#1f78b4")
    ax.set_yticks(range(len(top_labels)))
    ax.set_yticklabels(top_labels[::-1], fontsize=7)
    ax.set_xlabel("Mean |Gradient| (h=1 prediction)")
    ax.set_title("Token Importance via Gradient Attribution (Top 20)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "gradient_attribution.pdf", bbox_inches="tight")
    print(f"  ✓ {OUT}/gradient_attribution.pdf")
    plt.close()


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════
# 5. LightGBM Feature Importance (Baseline Comparison)
# ═══════════════════════════════════════════════════════════════

def lgbm_feature_importance(data):
    """Train LightGBM-C and extract feature importance.

    Shows which manual features LightGBM relies on — compare with
    RelPT-F's automatic path importance.
    """
    from relpt_forecast.baselines.lightgbm_forecast import (
        LightGBMForecaster, FeatureTier,
    )
    from relpt_forecast.pipeline.splits import forecast_origins, get_split_dates

    cfg = RestaurantConfig()
    splits = get_split_dates(cfg.temporal)
    restaurants = data.get_all("restaurant")
    train_origins = forecast_origins(
        splits["train"][0], splits["train"][1], 28, HORIZONS,
    )

    lgbm = LightGBMForecaster(data, tier=FeatureTier.C)
    lgbm.fit(restaurants, train_origins, HORIZONS)

    # Extract feature importance from h=1 model.
    model_h1 = lgbm._models[1]
    importance = model_h1.feature_importances_

    # Feature names (from extract_features Tier C order).
    feat_names = [
        # Tier A (4)
        "lag_1", "lag_7", "lag_14", "lag_28",
        # Tier B (+9)
        "mean_7d", "std_7d", "mean_14d", "std_14d",
        "mean_28d", "std_28d", "trend", "dow", "month",
        # Tier C (+17)
        "rest_type", "capacity", "region_income", "region_pop",
        "climate", "has_promo", "discount_pct",
        "past_promo_7d", "past_promo_14d", "past_promo_28d",
        "staff_count", "staff_deficit",
        "avg_price", "avg_margin", "item_diversity", "rev_per_item",
    ]

    # Pad names if needed.
    while len(feat_names) < len(importance):
        feat_names.append(f"feat_{len(feat_names)}")
    feat_names = feat_names[:len(importance)]

    # Sort by importance.
    sorted_idx = np.argsort(importance)[::-1][:15]  # top 15

    fig, ax = plt.subplots(figsize=(8, 5))
    top_names = [feat_names[i] for i in sorted_idx]
    top_vals = [importance[i] for i in sorted_idx]

    colors = []
    for name in top_names:
        if name.startswith("lag") or name.startswith("mean") or name.startswith("std") or name == "trend":
            colors.append("#66c2a5")  # temporal (green)
        elif name in ("dow", "month"):
            colors.append("#fc8d62")  # calendar (orange)
        else:
            colors.append("#8da0cb")  # relational (blue)

    ax.barh(range(len(top_names)), top_vals[::-1], color=colors[::-1])
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names[::-1], fontsize=8)
    ax.set_xlabel("Feature Importance (split count)")
    ax.set_title("LightGBM-C Feature Importance (h=1)\n"
                 "Green=temporal  Orange=calendar  Blue=relational (manual)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "lgbm_importance.pdf", bbox_inches="tight")
    print(f"  ✓ {OUT}/lgbm_importance.pdf")
    plt.close()

    # Print top features.
    print("  LightGBM-C top features:")
    for i in sorted_idx[:10]:
        print(f"    {feat_names[i]}: {importance[i]}")


if __name__ == "__main__":
    print("=" * 60)
    print("RelPT-Forecast Explainability Analysis")
    print("=" * 60)

    model, test_ds, paths, data, restaurants = load_model_and_data()

    print("\n1. Path Occlusion Analysis...")
    importance = path_occlusion(model, test_ds, paths)
    plot_path_importance(importance)

    print("\n2. Window Importance Analysis...")
    w_deltas = window_importance(model, test_ds)
    plot_window_importance(w_deltas)

    print("\n3. Promotion Detection Analysis...")
    promotion_analysis(model, test_ds, data, restaurants)

    print("\n4. Gradient Attribution...")
    gradient_attribution(model, test_ds, paths)

    print("\n5. LightGBM Feature Importance...")
    lgbm_feature_importance(data)

    print(f"\n{'='*60}")
    print(f"All explainability figures saved to {OUT}/")
    print(f"{'='*60}")
