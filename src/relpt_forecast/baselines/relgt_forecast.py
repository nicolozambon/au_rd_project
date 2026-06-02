"""RelGT-Forecast baseline: node-centric tokenization for forecasting.

Implements the RelGT approach (Dwivedi et al., ICLR 2026) adapted for
forecasting. Instead of enumerating FK paths (RelPT), samples K random
neighbor nodes from the restaurant's 2-hop neighborhood.

Key differences from RelPT-Forecast:
- Tokens are NODES, not PATHS
- No temporal windowing — all neighbors are pooled together
- No path-type identity — only node type is encoded
- The model sees WHAT is in the context but not HOW it got there

This baseline tests whether temporal windowing of FK paths (RelPT)
is better than random node sampling (RelGT) for forecasting.
"""

from __future__ import annotations

import random
import time
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from relpt.attention import LocalAttention
from relpt.tokenizer import HopEncoder, TimeEncoder

from relpt_forecast.generator import generate, GeneratedData
from relpt_forecast.generator.config import RestaurantConfig
from relpt_forecast.model.forecast_head import ForecastHead
from relpt_forecast.pipeline.forecast_dataset import _extract_features, _build_feature_matrices
from relpt_forecast.pipeline.splits import forecast_origins, get_split_dates


# ── Dataset: sample K random neighbors per (restaurant, origin) ──


class RelGTForecastDataset(Dataset):
    """Node-centric dataset: samples K neighbors from 2-hop neighborhood.

    For each restaurant on each forecast origin, samples K entities from:
    - Hop 0: the restaurant itself
    - Hop 1: region, promotions, staff_changes, daily_sales (direct FK)
    - Hop 2: menu_items (via daily_sales)

    All neighbors must have date < forecast_origin (temporal constraint).
    """

    def __init__(
        self,
        data: GeneratedData,
        restaurants: list,
        origins: list[date],
        horizons: list[int],
        K: int = 64,
        target_stats: dict | None = None,
    ) -> None:
        self.K = K
        self.horizons = horizons
        H = len(horizons)

        # Feature matrices (z-score normalized).
        all_types = ["restaurant", "region", "daily_sales", "menu_item", "promotion", "staff_change"]
        self.x_dict = _build_feature_matrices(data, all_types)
        self.in_dims = {k: v.shape[1] for k, v in self.x_dict.items()}
        d_max = max(v.shape[1] for v in self.x_dict.values())
        self.feat_dim = d_max

        # Type name ↔ code.
        self._type_to_code = {t: i for i, t in enumerate(sorted(all_types))}
        self._num_types = len(all_types)

        # PK → index.
        pk_to_idx: dict[str, dict] = {}
        for table in all_types:
            pk_to_idx[table] = {e.pk: i for i, e in enumerate(data.get_all(table))}

        # Daily revenue.
        daily_rev: dict[Any, dict[date, float]] = defaultdict(lambda: defaultdict(float))
        for s in data.get_all("daily_sales"):
            daily_rev[s.restaurant_pk][s.date] += s.revenue

        # Reverse indexes.
        ds_by_rest: dict[Any, list] = defaultdict(list)
        for i, s in enumerate(data.get_all("daily_sales")):
            ds_by_rest[s.restaurant_pk].append((i, s.date))

        promo_by_rest: dict[Any, list] = defaultdict(list)
        for i, p in enumerate(data.get_all("promotion")):
            promo_by_rest[p.restaurant_pk].append((i, getattr(p, "start_date", None)))

        staff_by_rest: dict[Any, list] = defaultdict(list)
        for i, sc in enumerate(data.get_all("staff_change")):
            staff_by_rest[sc.restaurant_pk].append((i, sc.date))

        ds_to_mi: dict[int, int] = {}
        mi_idx = pk_to_idx.get("menu_item", {})
        for i, ds in enumerate(data.get_all("daily_sales")):
            mi_i = mi_idx.get(ds.menu_item_pk, -1)
            if mi_i >= 0:
                ds_to_mi[i] = mi_i

        # Target normalization.
        if target_stats is None:
            self.target_stats = {}
            for rest in restaurants:
                vals = list(daily_rev.get(rest.pk, {}).values())
                mu = float(np.mean(vals)) if vals else 0.0
                std = float(np.std(vals)) + 1e-6 if vals else 1.0
                self.target_stats[rest.pk] = (mu, std)
        else:
            self.target_stats = target_stats

        # ── Pre-compute ─────────────────────────────────────────
        t0 = time.time()
        N_r = len(restaurants)
        N_o = len(origins)
        N = N_r * N_o

        self._node_features = np.zeros((N, K, d_max), dtype=np.float32)
        self._node_types = np.zeros((N, K), dtype=np.int32)
        self._node_hops = np.zeros((N, K), dtype=np.int32)
        self._node_times = np.full((N, K), -1.0, dtype=np.float32)
        self._node_valid = np.zeros((N, K), dtype=np.bool_)
        self._targets = np.zeros((N, H), dtype=np.float32)
        self._target_mu = np.zeros(N, dtype=np.float32)
        self._target_std = np.ones(N, dtype=np.float32)

        rng = random.Random(42)

        for ri, rest in enumerate(restaurants):
            rest_idx = pk_to_idx["restaurant"][rest.pk]
            region_idx = pk_to_idx.get("region", {}).get(rest.region_pk, -1)
            mu, std = self.target_stats[rest.pk]

            for oi, origin in enumerate(origins):
                n = ri * N_o + oi
                self._target_mu[n] = mu
                self._target_std[n] = std
                origin_ord = origin.toordinal()

                # Build neighbor pool.
                neighbors: list[tuple[str, int, int, float]] = []  # (type, idx, hop, time_days)

                # Hop 0: self.
                neighbors.append(("restaurant", rest_idx, 0, 0.0))

                # Hop 1: region.
                if region_idx >= 0:
                    neighbors.append(("region", region_idx, 1, -1.0))

                # Hop 1: daily_sales (before origin).
                for dsi, dsd in ds_by_rest.get(rest.pk, []):
                    if dsd < origin:
                        neighbors.append(("daily_sales", dsi, 1, (origin_ord - dsd.toordinal())))

                # Hop 1: promotions (started before origin).
                for pi, pd in promo_by_rest.get(rest.pk, []):
                    if pd is not None and pd < origin:
                        neighbors.append(("promotion", pi, 1, (origin_ord - pd.toordinal())))

                # Hop 1: staff_changes (before origin).
                for sci, scd in staff_by_rest.get(rest.pk, []):
                    if scd < origin:
                        neighbors.append(("staff_change", sci, 1, (origin_ord - scd.toordinal())))

                # Hop 2: menu_items (via daily_sales).
                mi_seen = set()
                for dsi, dsd in ds_by_rest.get(rest.pk, []):
                    if dsd < origin and dsi in ds_to_mi:
                        mi = ds_to_mi[dsi]
                        if mi not in mi_seen:
                            mi_seen.add(mi)
                            neighbors.append(("menu_item", mi, 2, (origin_ord - dsd.toordinal())))

                # Sample K neighbors.
                if len(neighbors) >= K:
                    sampled = [neighbors[0]] + rng.sample(neighbors[1:], K - 1)
                elif len(neighbors) > 0:
                    sampled = neighbors + rng.choices(neighbors, k=K - len(neighbors))
                else:
                    sampled = [("restaurant", rest_idx, 0, 0.0)] * K

                # Fill arrays.
                for ki, (tname, tidx, hop, tdays) in enumerate(sampled[:K]):
                    tc = self._type_to_code[tname]
                    x = self.x_dict[tname]
                    d_type = x.shape[1]
                    self._node_features[n, ki, :d_type] = x[tidx].numpy()
                    self._node_types[n, ki] = tc
                    self._node_hops[n, ki] = hop
                    self._node_times[n, ki] = tdays
                    self._node_valid[n, ki] = True

                # Targets.
                rev = daily_rev.get(rest.pk, {})
                for hi, h in enumerate(horizons):
                    raw = rev.get(origin + timedelta(days=h), 0.0)
                    self._targets[n, hi] = (raw - mu) / std

        print(f"    RelGT pre-computed {N} samples in {time.time() - t0:.1f}s")

    def __len__(self) -> int:
        return self._targets.shape[0]

    def __getitem__(self, idx: int) -> int:
        return idx

    def collate(self, indices: list[int]) -> dict[str, Any]:
        idx = np.array(indices)
        B = len(idx)
        return {
            "node_features": torch.from_numpy(self._node_features[idx]),
            "node_types": torch.from_numpy(self._node_types[idx]).long(),
            "node_hops": torch.from_numpy(self._node_hops[idx]).long(),
            "node_times": torch.from_numpy(self._node_times[idx]),
            "node_valid": torch.from_numpy(self._node_valid[idx].copy()),
            "targets": torch.from_numpy(self._targets[idx]),
            "target_mu": torch.from_numpy(self._target_mu[idx]),
            "target_std": torch.from_numpy(self._target_std[idx]),
            "B": B,
            "K": self.K,
        }


# ── Model ───────────────────────────────────────────────────────


class RelGTForecast(nn.Module):
    """RelGT-style forecasting: node-centric tokenization.

    Tokens = sampled NODES (not FK paths).
    4-element encoding: features + type + hop + time.
    No path-type identity, no temporal windowing.
    """

    def __init__(
        self,
        feat_dim: int,
        channels: int = 128,
        num_types: int = 6,
        num_horizons: int = 4,
        num_layers: int = 2,
        num_heads: int = 2,
        ff_dropout: float = 0.3,
        attn_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.channels = channels

        self.feat_enc = nn.Sequential(
            nn.Linear(feat_dim, channels), nn.ReLU(), nn.Linear(channels, channels),
        )
        self.type_enc = nn.Embedding(num_types + 1, channels)
        self.hop_enc = HopEncoder(3, channels)
        self.time_enc = TimeEncoder(channels)

        self.ln_feat = nn.LayerNorm(channels)
        self.ln_type = nn.LayerNorm(channels)
        self.ln_hop = nn.LayerNorm(channels)
        self.ln_time = nn.LayerNorm(channels)

        self.mix = nn.Sequential(
            nn.Linear(4 * channels, 2 * channels), nn.ReLU(), nn.Linear(2 * channels, channels),
        )

        self.backbone = LocalAttention(
            dim=channels, num_layers=num_layers, num_heads=num_heads,
            ff_dropout=ff_dropout, attn_dropout=attn_dropout,
        )
        self.ln = nn.LayerNorm(channels)
        self.head = ForecastHead(channels, num_horizons, ff_dropout)

    def forward(self, batch: dict[str, Any]) -> torch.Tensor:
        feats = batch["node_features"]   # [B, K, d_max]
        types = batch["node_types"]      # [B, K]
        hops = batch["node_hops"]        # [B, K]
        times = batch["node_times"]      # [B, K]

        B, K, d_in = feats.shape

        h_feat = self.ln_feat(self.feat_enc(feats.reshape(B * K, d_in)).reshape(B, K, -1))
        h_type = self.ln_type(self.type_enc(types))
        h_hop = self.ln_hop(self.hop_enc(hops))
        h_time = self.ln_time(self.time_enc(times))

        tokens = self.mix(torch.cat([h_feat, h_type, h_hop, h_time], dim=-1))  # [B, K, d]

        h = self.ln(self.backbone(tokens))  # [B, d]
        return self.head(h)  # [B, H]

    def __repr__(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        return f"RelGTForecast(d={self.channels}, params={total:,})"


# ── Training runner ─────────────────────────────────────────────


def run_relgt_forecast(
    data_cfg: RestaurantConfig | None = None,
    K: int = 64,
    channels: int = 128,
    epochs: int = 50,
    batch_size: int = 256,
    patience: int = 10,
    lr: float = 1e-3,
) -> dict[str, float]:
    """Train and evaluate RelGT-Forecast."""
    data_cfg = data_cfg or RestaurantConfig()
    horizons = [1, 7, 14, 28]

    print("Generating data...", end=" ", flush=True)
    data = generate(data_cfg)
    print(f"done ({data.count('daily_sales')} sales)")

    splits = get_split_dates(data_cfg.temporal)
    restaurants = data.get_all("restaurant")

    # Datasets.
    train_origins = forecast_origins(splits["train"][0], splits["train"][1], 28, horizons)
    train_ds = RelGTForecastDataset(data, restaurants, train_origins, horizons, K=K)

    datasets = {"train": train_ds}
    for sname in ("val", "test"):
        s, e = splits[sname]
        origins = forecast_origins(s, e, 28, horizons)
        ds = RelGTForecastDataset(data, restaurants, origins, horizons, K=K,
                                   target_stats=train_ds.target_stats)
        datasets[sname] = ds
        print(f"  {sname}: {len(ds)} samples")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=train_ds.collate)
    val_loader = DataLoader(datasets["val"], batch_size=batch_size, collate_fn=datasets["val"].collate)
    test_loader = DataLoader(datasets["test"], batch_size=batch_size, collate_fn=datasets["test"].collate)

    # Device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = RelGTForecast(
        feat_dim=train_ds.feat_dim, channels=channels,
        num_types=train_ds._num_types, num_horizons=len(horizons),
    ).to(device)
    print(f"Model: {model}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val = float("inf")
    best_state = None
    patience_counter = 0

    print(f"\nTraining for up to {epochs} epochs (patience={patience})...")
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss, n = 0.0, 0
        for batch in train_loader:
            for key in ("node_features", "node_types", "node_hops", "node_times", "node_valid", "targets", "target_mu", "target_std"):
                if isinstance(batch.get(key), torch.Tensor):
                    batch[key] = batch[key].to(device)
            pred = model(batch)
            loss = F.smooth_l1_loss(pred, batch["targets"])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * batch["B"]
            n += batch["B"]

        # Eval.
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                for key in ("node_features", "node_types", "node_hops", "node_times", "targets", "target_mu", "target_std"):
                    if isinstance(batch.get(key), torch.Tensor):
                        batch[key] = batch[key].to(device)
                pred_z = model(batch)
                mu = batch["target_mu"].unsqueeze(-1)
                std = batch["target_std"].unsqueeze(-1)
                val_preds.append((pred_z * std + mu).cpu())
                val_targets.append((batch["targets"] * std + mu).cpu())

        preds = torch.cat(val_preds)
        targets = torch.cat(val_targets)
        val_mae = (preds - targets).abs().mean().item()

        improved = val_mae < best_val
        if improved:
            best_val = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        scheduler.step()
        marker = " *" if improved else ""
        print(f"  epoch {epoch + 1:3d} | train_loss={total_loss / n:8.4f} | val_mae={val_mae:8.1f}{marker}")

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    print(f"\nTraining done in {time.time() - t0:.1f}s")

    # Test.
    if best_state:
        model.load_state_dict(best_state)
        model.to(device)
    model.eval()
    test_preds, test_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            for key in ("node_features", "node_types", "node_hops", "node_times", "targets", "target_mu", "target_std"):
                if isinstance(batch.get(key), torch.Tensor):
                    batch[key] = batch[key].to(device)
            pred_z = model(batch)
            mu = batch["target_mu"].unsqueeze(-1)
            std = batch["target_std"].unsqueeze(-1)
            test_preds.append((pred_z * std + mu).cpu())
            test_targets.append((batch["targets"] * std + mu).cpu())

    preds = torch.cat(test_preds)
    targets = torch.cat(test_targets)

    results: dict[str, float] = {}
    for i, h in enumerate(horizons):
        results[f"mae_h{h}"] = (preds[:, i] - targets[:, i]).abs().mean().item()
    results["mae_overall"] = (preds - targets).abs().mean().item()

    print("\nTest Results:")
    for k, v in results.items():
        print(f"  {k}: {v:.2f}")
    return results


if __name__ == "__main__":
    run_relgt_forecast()
