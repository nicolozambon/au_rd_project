"""End-to-end training and evaluation for RelPT-Forecast."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from relpt_forecast.generator import generate, GeneratedData
from relpt_forecast.generator.config import RestaurantConfig
from relpt_forecast.model.relpt_forecast import RelPTForecast
from relpt_forecast.pipeline.forecast_dataset import ForecastDataset
from relpt_forecast.pipeline.schema import enumerate_restaurant_paths
from relpt_forecast.pipeline.splits import forecast_origins, get_split_dates
from relpt_forecast.pipeline.temporal_windower import WindowConfig


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    channels: int = 128
    num_layers: int = 2
    num_heads: int = 2
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 50
    batch_size: int = 256
    patience: int = 10
    horizons: list[int] = field(default_factory=lambda: [1, 7, 14, 28])
    window_size_days: int = 7
    num_windows: int = 4
    ff_dropout: float = 0.3
    attn_dropout: float = 0.3
    num_restaurants: int | None = None
    exclude_dst_types: set[str] | None = None  # ablation: mask out path types
    collapse_windows: bool = False  # ablation: 1 window instead of 4


def _generate_cached(data_cfg: RestaurantConfig) -> GeneratedData:
    """Generate data with pickle cache keyed by seed."""
    import hashlib
    import pickle
    from pathlib import Path

    cache_dir = Path("results/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(
        f"{data_cfg.seed}_{data_cfg.chain}_{data_cfg.temporal}".encode()
    ).hexdigest()[:12]
    cache_path = cache_dir / f"data_{key}.pkl"

    if cache_path.exists():
        print(f"Loading cached data from {cache_path}...", end=" ", flush=True)
        t0 = time.time()
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        print(f"done ({time.time() - t0:.1f}s, {data.count('daily_sales')} sales)")
        return data

    print("Generating data...", end=" ", flush=True)
    t0 = time.time()
    data = generate(data_cfg)
    print(f"done ({time.time() - t0:.1f}s, {data.count('daily_sales')} sales)")

    with open(cache_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  cached to {cache_path}")
    return data


def build_datasets(
    data_cfg: RestaurantConfig,
    train_cfg: TrainConfig,
) -> tuple[ForecastDataset, ForecastDataset, ForecastDataset]:
    """Generate data and build train/val/test datasets."""
    data = _generate_cached(data_cfg)

    paths, _ = enumerate_restaurant_paths()
    splits = get_split_dates(data_cfg.temporal)
    wc = WindowConfig(train_cfg.window_size_days, train_cfg.num_windows)
    lookback = wc.lookback_days

    restaurants = data.get_all("restaurant")
    if train_cfg.num_restaurants is not None:
        restaurants = restaurants[: train_cfg.num_restaurants]

    # Build train first to get target normalization stats.
    train_origins = forecast_origins(
        splits["train"][0], splits["train"][1], lookback, train_cfg.horizons,
    )
    ds_kwargs = {}
    if train_cfg.exclude_dst_types:
        ds_kwargs["exclude_dst_types"] = train_cfg.exclude_dst_types
    if train_cfg.collapse_windows:
        ds_kwargs["collapse_windows"] = True

    train_ds = ForecastDataset(
        data, paths, restaurants, train_origins, train_cfg.horizons, wc,
        **ds_kwargs,
    )
    print(f"  train: {len(train_ds)} samples, {len(train_origins)} origins")

    # Val/test share training normalization stats.
    datasets = {"train": train_ds}
    for split_name in ("val", "test"):
        start, end = splits[split_name]
        origins = forecast_origins(start, end, lookback, train_cfg.horizons)
        ds = ForecastDataset(
            data, paths, restaurants, origins, train_cfg.horizons, wc,
            target_stats=train_ds.target_stats,
            **ds_kwargs,
        )
        datasets[split_name] = ds
        print(f"  {split_name}: {len(ds)} samples, {len(origins)} origins")

    return datasets["train"], datasets["val"], datasets["test"]


# ── Device helpers ──────────────────────────────────────────────


def _to_device(batch: dict, device: torch.device) -> dict:
    """Move batch tensors to device."""
    for key in ("path_ids", "hop_depths", "times", "window_ids",
                "has_dest", "targets", "target_mu", "target_std",
                "raw_features", "feat_mask", "dest_type_codes"):
        if key in batch and isinstance(batch[key], torch.Tensor):
            batch[key] = batch[key].to(device)
    return batch


# ── Train / Eval ────────────────────────────────────────────────


def train_epoch(
    model: RelPTForecast,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train one epoch. Loss is in z-score space."""
    model.train()
    total_loss = 0.0
    n = 0

    for batch in loader:
        batch = _to_device(batch, device)
        pred = model(batch)  # [B, H] in z-score space
        loss = F.smooth_l1_loss(pred, batch["targets"])

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * batch["B"]
        n += batch["B"]

    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(
    model: RelPTForecast,
    loader: DataLoader,
    horizons: list[int],
    device: torch.device,
) -> dict[str, float]:
    """Evaluate model. Denormalizes to original scale for MAE."""
    model.eval()
    all_preds = []
    all_targets = []

    for batch in loader:
        batch = _to_device(batch, device)
        pred_z = model(batch)  # [B, H] z-score

        # Denormalize: pred_real = pred_z * std + mu
        mu = batch["target_mu"].unsqueeze(-1)   # [B, 1]
        std = batch["target_std"].unsqueeze(-1)  # [B, 1]
        pred_real = pred_z * std + mu
        target_real = batch["targets"] * std + mu

        all_preds.append(pred_real.cpu())
        all_targets.append(target_real.cpu())

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)

    results: dict[str, float] = {}
    for i, h in enumerate(horizons):
        mae = (preds[:, i] - targets[:, i]).abs().mean().item()
        results[f"mae_h{h}"] = mae
    results["mae_overall"] = (preds - targets).abs().mean().item()
    return results


# ── Main ────────────────────────────────────────────────────────


def run(
    data_cfg: RestaurantConfig | None = None,
    train_cfg: TrainConfig | None = None,
) -> dict[str, float]:
    """Full training pipeline."""
    data_cfg = data_cfg or RestaurantConfig()
    train_cfg = train_cfg or TrainConfig()

    train_ds, val_ds, test_ds = build_datasets(data_cfg, train_cfg)

    train_loader = DataLoader(
        train_ds, batch_size=train_cfg.batch_size,
        shuffle=True, collate_fn=train_ds.collate,
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg.batch_size,
        collate_fn=val_ds.collate,
    )
    test_loader = DataLoader(
        test_ds, batch_size=train_cfg.batch_size,
        collate_fn=test_ds.collate,
    )

    paths, _ = enumerate_restaurant_paths()
    num_paths = max(p.path_id for p in paths) + 1

    # Device.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"\nDevice: {device}")

    # Get feat_dim from a sample collate.
    sample_batch = train_ds.collate([0])
    feat_dim = sample_batch["raw_features"].shape[-1]

    model = RelPTForecast(
        feat_dim=feat_dim,
        channels=train_cfg.channels,
        num_paths=num_paths,
        num_horizons=len(train_cfg.horizons),
        num_layers=train_cfg.num_layers,
        num_heads=train_cfg.num_heads,
        ff_dropout=train_cfg.ff_dropout,
        attn_dropout=train_cfg.attn_dropout,
    ).to(device)
    print(f"Model: {model}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg.epochs,
    )

    best_val_mae = float("inf")
    best_state = None
    patience_counter = 0

    print(f"\nTraining for up to {train_cfg.epochs} epochs (patience={train_cfg.patience})...")
    t0 = time.time()

    for epoch in range(train_cfg.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate(model, val_loader, train_cfg.horizons, device)
        scheduler.step()

        val_mae = val_metrics["mae_overall"]
        improved = val_mae < best_val_mae
        if improved:
            best_val_mae = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        marker = " *" if improved else ""
        print(
            f"  epoch {epoch + 1:3d} | "
            f"train_loss={train_loss:8.4f} | "
            f"val_mae={val_mae:8.1f}{marker}"
        )

        if patience_counter >= train_cfg.patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    elapsed = time.time() - t0
    print(f"\nTraining done in {elapsed:.1f}s")

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    test_metrics = evaluate(model, test_loader, train_cfg.horizons, device)

    print("\nTest Results:")
    for key, val in test_metrics.items():
        print(f"  {key}: {val:.2f}")

    return test_metrics


if __name__ == "__main__":
    run()
