"""Vectorized forecast dataset — faithful to RelPT architecture.

Stores raw multi-instance destination indices per (sample, path, window).
The model's FeatureEncoder (per-type MLP) + AttentionPool handles
feature extraction and aggregation — zero manual feature engineering.

The ONLY difference from thesis RelPT: multi-instance destinations are
partitioned into temporal windows BEFORE being passed to AttentionPool.
"""

from __future__ import annotations

import time as _time
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from relpt_forecast.generator.base import GeneratedData
from relpt_forecast.models.base import RestaurantEntity
from relpt_forecast.pipeline.schema import ClassifiedPath
from relpt_forecast.pipeline.temporal_windower import WindowConfig


# ── Feature extraction (for x_dict) ────────────────────────────


# ── Categorical registries (built once per table type) ──────────
_ENUM_REGISTRIES: dict[str, dict[str, int]] = {}


def _get_enum_code(enum_val) -> float:
    """Map StrEnum to a stable integer code (not hash)."""
    from enum import StrEnum
    if not isinstance(enum_val, StrEnum):
        return 0.0
    key = type(enum_val).__name__
    if key not in _ENUM_REGISTRIES:
        # Build registry from all members of this enum type.
        _ENUM_REGISTRIES[key] = {
            m.value: i for i, m in enumerate(type(enum_val))
        }
    return float(_ENUM_REGISTRIES[key].get(enum_val.value, 0))


def _extract_features(entity: RestaurantEntity) -> list[float]:
    """Extract numerical features from an entity as a flat float list.

    Uses stable integer codes for categoricals (not hash).
    """
    from datetime import datetime
    from enum import StrEnum
    from uuid import UUID

    epoch = date(2020, 1, 1)
    feats: list[float] = []
    for name, value in entity.__dict__.items():
        if name.startswith("_") or name == "pk" or name.endswith("_pk"):
            continue
        if isinstance(value, bool):
            feats.append(float(value))
        elif isinstance(value, StrEnum):
            feats.append(_get_enum_code(value))
        elif isinstance(value, (int, float)):
            feats.append(float(value))
        elif isinstance(value, datetime):
            feats.append(float((value.date() - epoch).days))
        elif isinstance(value, date):
            feats.append(float((value - epoch).days))
        elif isinstance(value, (str, UUID)):
            continue
        elif value is None:
            feats.append(0.0)
    return feats


def _build_feature_matrices(
    data: GeneratedData, table_names: list[str],
) -> dict[str, torch.Tensor]:
    """Build per-type feature matrices with Z-SCORE NORMALIZATION.

    Returns dict[type → Tensor[N_type, feat_dim]], z-score normalized
    per column so all features have mean≈0 and std≈1.
    """
    result: dict[str, torch.Tensor] = {}
    for table in table_names:
        entities = data.get_all(table)
        if not entities:
            continue
        rows = [_extract_features(e) for e in entities]
        if not rows or not rows[0]:
            result[table] = torch.zeros(len(entities), 1)
            continue
        t = torch.tensor(rows, dtype=torch.float32)

        # Z-score normalization per column.
        mean = t.mean(dim=0, keepdim=True)
        std = t.std(dim=0, keepdim=True).clamp(min=1e-6)
        result[table] = (t - mean) / std
    return result


# ── Dataset ─────────────────────────────────────────────────────

# Max destinations per (sample, slot).
MAX_INST = 16  # Thesis uses 32; 16 balances info vs speed


class ForecastDataset(Dataset):
    """Forecast dataset faithful to RelPT architecture.

    Stores raw multi-instance destination indices per slot.
    The model's FeatureEncoder + AttentionPool handles everything.
    """

    def __init__(
        self,
        data: GeneratedData,
        paths: list[ClassifiedPath],
        restaurants: list[RestaurantEntity],
        origins: list[date],
        horizons: list[int],
        window_config: WindowConfig | None = None,
        target_stats: dict[Any, tuple[float, float]] | None = None,
        exclude_dst_types: set[str] | None = None,
        collapse_windows: bool = False,
    ) -> None:
        wc = window_config or WindowConfig()
        self.horizons = horizons
        H = len(horizons)

        # Filter out excluded path types (for ablation).
        if exclude_dst_types:
            paths = [p for p in paths if p.dst_type not in exclude_dst_types]

        # Collapse windows: use 1 window instead of num_windows (ablation).
        if collapse_windows:
            wc = WindowConfig(
                window_size_days=wc.window_size_days * wc.num_windows,
                num_windows=1,
            )

        static_paths = [p for p in paths if not p.is_temporal]
        temporal_paths = [p for p in paths if p.is_temporal]
        P = len(static_paths) + len(temporal_paths) * wc.num_windows
        self.P_total = P

        N_r = len(restaurants)
        N_o = len(origins)
        N = N_r * N_o

        # ── Feature matrices (raw entity features, shared) ──────
        all_types = list({p.dst_type for p in paths})
        self.x_dict = _build_feature_matrices(data, all_types)
        self.in_dims = {k: v.shape[1] for k, v in self.x_dict.items()}

        # Type name ↔ integer code.
        type_names = sorted(all_types)
        self._type_to_code = {t: i for i, t in enumerate(type_names)}
        self._code_to_type = {i: t for t, i in self._type_to_code.items()}

        # ── PK → index maps ────────────────────────────────────
        pk_to_idx: dict[str, dict[Any, int]] = {}
        for table in all_types:
            pk_to_idx[table] = {e.pk: i for i, e in enumerate(data.get_all(table))}

        # ── Daily revenue for targets ───────────────────────────
        daily_rev: dict[Any, dict[date, float]] = defaultdict(lambda: defaultdict(float))
        for s in data.get_all("daily_sales"):
            daily_rev[s.restaurant_pk][s.date] += s.revenue

        # ── Reverse FK indexes ──────────────────────────────────
        reverse_data: dict[str, dict[Any, list[tuple[int, date]]]] = {}
        for p in temporal_paths:
            table = p.dst_type
            if table in reverse_data:
                continue
            idx_map: dict[Any, list[tuple[int, date]]] = defaultdict(list)
            for i, e in enumerate(data.get_all(table)):
                rpk = getattr(e, "restaurant_pk", None)
                edate = getattr(e, "date", None) or getattr(e, "start_date", None)
                if rpk is not None and edate is not None:
                    idx_map[rpk].append((i, edate))
            for rpk in idx_map:
                idx_map[rpk].sort(key=lambda x: x[1])
            reverse_data[table] = dict(idx_map)

        # ── Menu item resolution (depth-2: daily_sales→menu_item) ──
        ds_to_mi: dict[int, int] = {}
        mi_idx_map = pk_to_idx.get("menu_item", {})
        for i, ds in enumerate(data.get_all("daily_sales")):
            mi_i = mi_idx_map.get(ds.menu_item_pk, -1)
            if mi_i >= 0:
                ds_to_mi[i] = mi_i

        # ── Target normalization ────────────────────────────────
        if target_stats is None:
            self.target_stats: dict[Any, tuple[float, float]] = {}
            for rest in restaurants:
                vals = list(daily_rev.get(rest.pk, {}).values())
                mu = float(np.mean(vals)) if vals else 0.0
                std = float(np.std(vals)) + 1e-6 if vals else 1.0
                self.target_stats[rest.pk] = (mu, std)
        else:
            self.target_stats = target_stats

        # ── PRE-COMPUTE arrays ──────────────────────────────────
        t0 = _time.time()

        self._path_ids = np.zeros((N, P), dtype=np.int32)
        self._hop_depths = np.zeros((N, P), dtype=np.int8)
        self._times = np.full((N, P), -1.0, dtype=np.float32)
        self._window_ids = np.full((N, P), -1, dtype=np.int32)
        self._has_dest = np.zeros((N, P), dtype=np.bool_)
        self._targets = np.zeros((N, H), dtype=np.float32)
        self._target_mu = np.zeros(N, dtype=np.float32)
        self._target_std = np.ones(N, dtype=np.float32)

        # Multi-instance: store dest type code + up to MAX_INST indices per slot.
        self._dest_type_codes = np.zeros((N, P), dtype=np.int32)
        self._multi_dest = np.full((N, P, MAX_INST), -1, dtype=np.int32)
        self._multi_count = np.zeros((N, P), dtype=np.int32)
        self._lag_features = np.zeros((N, 7), dtype=np.float32)  # lag1,7,14,28 + roll7 + dow + month

        for ri, rest in enumerate(restaurants):
            rest_idx = pk_to_idx["restaurant"][rest.pk]
            region_idx = pk_to_idx.get("region", {}).get(rest.region_pk, -1)
            mu, std = self.target_stats[rest.pk]

            # Reverse entries for this restaurant.
            rest_reverse: dict[str, list[tuple[int, date]]] = {}
            for table in reverse_data:
                rest_reverse[table] = reverse_data[table].get(rest.pk, [])

            # Depth-2 menu_item entries.
            ds_entries = rest_reverse.get("daily_sales", [])
            mi_entries = [(ds_to_mi[dsi], dsd) for dsi, dsd in ds_entries if dsi in ds_to_mi]

            for oi, origin in enumerate(origins):
                n = ri * N_o + oi
                self._target_mu[n] = mu
                self._target_std[n] = std
                slot = 0
                origin_ord = origin.toordinal()

                # ── Static paths (self token gets LAG FEATURES) ──
                for p in static_paths:
                    self._path_ids[n, slot] = p.path_id
                    self._hop_depths[n, slot] = p.depth
                    if p.depth == 0:
                        self._has_dest[n, slot] = True
                        self._dest_type_codes[n, slot] = self._type_to_code["restaurant"]
                        self._multi_dest[n, slot, 0] = rest_idx
                        self._multi_count[n, slot] = 1
                        # Store lag features for the self token.
                        rev = daily_rev.get(rest.pk, {})
                        lag_1 = rev.get(origin - timedelta(days=1), 0.0)
                        lag_7 = rev.get(origin - timedelta(days=7), 0.0)
                        lag_14 = rev.get(origin - timedelta(days=14), 0.0)
                        lag_28 = rev.get(origin - timedelta(days=28), 0.0)
                        # Rolling mean 7 days.
                        roll_7 = sum(
                            rev.get(origin - timedelta(days=d), 0.0)
                            for d in range(1, 8)
                        ) / 7.0
                        # Normalize lags by restaurant std.
                        self._lag_features[n] = np.array([
                            (lag_1 - mu) / std,
                            (lag_7 - mu) / std,
                            (lag_14 - mu) / std,
                            (lag_28 - mu) / std,
                            (roll_7 - mu) / std,
                            float(origin.weekday()) / 6.0,  # 0-1
                            float(origin.month - 1) / 11.0,  # 0-1
                        ], dtype=np.float32)
                    elif p.dst_type == "region" and region_idx >= 0:
                        self._has_dest[n, slot] = True
                        self._dest_type_codes[n, slot] = self._type_to_code["region"]
                        self._multi_dest[n, slot, 0] = region_idx
                        self._multi_count[n, slot] = 1
                    slot += 1

                # ── Temporal paths × windows ────────────────────
                for p in temporal_paths:
                    if p.depth == 2 and p.dst_type == "menu_item":
                        entries = mi_entries
                        dest_type = "menu_item"
                    else:
                        entries = rest_reverse.get(p.dst_type, [])
                        dest_type = p.dst_type

                    tc = self._type_to_code[dest_type]

                    for w in range(wc.num_windows):
                        self._path_ids[n, slot] = p.path_id
                        self._hop_depths[n, slot] = p.depth
                        self._window_ids[n, slot] = w
                        self._dest_type_codes[n, slot] = tc

                        w_end = origin - timedelta(days=w * wc.window_size_days)
                        w_start = w_end - timedelta(days=wc.window_size_days)
                        w_end_ord = w_end.toordinal()
                        w_start_ord = w_start.toordinal()

                        # Collect destination indices in window (most recent MAX_INST).
                        window_dests: list[tuple[int, int]] = []  # (eidx, d_ord)
                        for eidx, edate in entries:
                            d_ord = edate.toordinal()
                            if d_ord < w_start_ord:
                                continue
                            if d_ord >= w_end_ord or d_ord >= origin_ord:
                                break
                            window_dests.append((eidx, d_ord))

                        if window_dests:
                            # Keep MAX_INST most recent.
                            recent = window_dests[-MAX_INST:]
                            self._has_dest[n, slot] = True
                            self._multi_count[n, slot] = len(recent)
                            for mi, (eidx, d_ord) in enumerate(recent):
                                self._multi_dest[n, slot, mi] = eidx
                            time_sum = sum(origin_ord - d for _, d in recent)
                            self._times[n, slot] = time_sum / len(recent)

                        slot += 1

                # ── Targets (z-score) ───────────────────────────
                rev = daily_rev.get(rest.pk, {})
                for hi, h in enumerate(horizons):
                    raw = rev.get(origin + timedelta(days=h), 0.0)
                    self._targets[n, hi] = (raw - mu) / std

        elapsed = _time.time() - t0
        print(f"    pre-computed {N} samples in {elapsed:.1f}s")

    def __len__(self) -> int:
        return self._targets.shape[0]

    def __getitem__(self, idx: int) -> int:
        return idx

    def collate(self, indices: list[int]) -> dict[str, Any]:
        """Build batched dict with pre-gathered raw features [B, P, M, d_max].

        Gathers raw features from x_dict using pre-computed dest indices.
        The tokenizer receives ready-made tensors — zero Python loops
        in the forward pass.
        """
        idx = np.array(indices)
        B = len(idx)
        P = self.P_total
        M = MAX_INST

        has_np = self._has_dest[idx]        # [B, P]
        multi = self._multi_dest[idx]       # [B, P, M]
        counts = self._multi_count[idx]     # [B, P]
        dtc = self._dest_type_codes[idx]    # [B, P]

        # Find the max feature dim across all types.
        d_max = max(v.shape[1] for v in self.x_dict.values()) if self.x_dict else 1

        # Pre-gather raw features into [B, P, M, d_max] tensor.
        raw_features = np.zeros((B, P, M, d_max), dtype=np.float32)
        feat_mask = np.zeros((B, P, M), dtype=np.bool_)

        for tc, type_name in self._code_to_type.items():
            if type_name not in self.x_dict:
                continue
            x_np = self.x_dict[type_name].numpy()
            d_type = x_np.shape[1]

            # Find all (b, p) positions that have this type.
            type_match = dtc == tc  # [B, P]
            valid = has_np & type_match  # [B, P]

            for b in range(B):
                for p in range(P):
                    if not valid[b, p]:
                        continue
                    n = int(counts[b, p])
                    for m in range(n):
                        ni = int(multi[b, p, m])
                        if ni >= 0 and ni < x_np.shape[0]:
                            raw_features[b, p, m, :d_type] = x_np[ni]
                            feat_mask[b, p, m] = True

        # Inject lag features into self token (slot 0, instance 0).
        lag = self._lag_features[idx]  # [B, 7]
        d_lag = lag.shape[1]
        # Expand d_max if lag features are wider.
        if d_lag > d_max:
            new_raw = np.zeros((B, P, M, d_lag), dtype=np.float32)
            new_raw[:, :, :, :d_max] = raw_features
            raw_features = new_raw
            d_max = d_lag
        # Write lag features into slot 0, instance 0.
        raw_features[:, 0, 0, :d_lag] = lag
        feat_mask[:, 0, 0] = True

        return {
            "path_ids": torch.from_numpy(self._path_ids[idx]).long(),
            "hop_depths": torch.from_numpy(self._hop_depths[idx].astype(np.int64)),
            "times": torch.from_numpy(self._times[idx]),
            "window_ids": torch.from_numpy(self._window_ids[idx]).long(),
            "has_dest": torch.from_numpy(has_np.copy()),
            "targets": torch.from_numpy(self._targets[idx]),
            "target_mu": torch.from_numpy(self._target_mu[idx]),
            "target_std": torch.from_numpy(self._target_std[idx]),
            "raw_features": torch.from_numpy(raw_features),
            "feat_mask": torch.from_numpy(feat_mask),
            "dest_type_codes": torch.from_numpy(dtc).long(),
            "B": B,
            "P": P,
            "M": M,
        }
