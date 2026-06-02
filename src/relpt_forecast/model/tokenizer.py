"""Forecast tokenizer — 5-element, fully tensorized.

Receives pre-gathered raw features [B, P, M, d_max] from the dataset.
Encodes via a SINGLE shared MLP (not per-type — raw features are
already heterogeneous and padded to d_max). Uses batched AttentionPool
for multi-instance aggregation. ZERO Python loops in forward.

Token = MLP(h_feat ‖ h_path ‖ h_hop ‖ h_time ‖ h_window)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from relpt.tokenizer import HopEncoder, PathTypeEncoder, TimeEncoder


class WindowPositionEncoder(nn.Module):
    """Learnable embedding for temporal window index."""

    def __init__(self, max_windows: int, dim: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(max_windows + 1, dim)

    def forward(self, window_ids: torch.Tensor) -> torch.Tensor:
        return self.emb(window_ids + 1)


class ForecastTokenizer(nn.Module):
    """5-element tokenizer — fully tensorized forward pass.

    The dataset provides raw_features[B, P, M, d_max] and
    feat_mask[B, P, M]. This tokenizer:
    1. Encodes ALL features in one batched MLP call
    2. Aggregates multi-instance via batched AttentionPool (one call)
    3. Mixes with path/hop/time/window encodings

    Zero Python loops. Pure tensor ops.
    """

    def __init__(
        self,
        feat_dim: int,
        channels: int,
        num_paths: int,
        max_depth: int = 2,
        max_windows: int = 4,
    ) -> None:
        super().__init__()
        self.channels = channels

        # Shared feature encoder (z-score normalized inputs).
        self.feat_enc = nn.Sequential(
            nn.Linear(feat_dim, channels),
            nn.ReLU(),
            nn.Linear(channels, channels),
        )

        # Null embedding for empty slots.
        self._null = nn.Embedding(num_paths + 1, channels)
        nn.init.normal_(self._null.weight, std=0.02)

        # Attention pooling query for multi-instance.
        self._pool_query = nn.Parameter(torch.randn(1, 1, channels) * 0.02)
        self._pool_scale = channels ** -0.5

        # Other encoders (from relpt).
        self.path_enc = PathTypeEncoder(num_paths, channels)
        self.hop_enc = HopEncoder(max_depth, channels)
        self.time_enc = TimeEncoder(channels)
        self.window_enc = WindowPositionEncoder(max_windows, channels)

        # Layer norms.
        self.ln_feat = nn.LayerNorm(channels)
        self.ln_path = nn.LayerNorm(channels)
        self.ln_hop = nn.LayerNorm(channels)
        self.ln_time = nn.LayerNorm(channels)
        self.ln_window = nn.LayerNorm(channels)

        # 5-way mix.
        self.mix = nn.Sequential(
            nn.Linear(5 * channels, 2 * channels),
            nn.ReLU(),
            nn.Linear(2 * channels, channels),
        )

    def forward(self, batch: dict[str, Any]) -> torch.Tensor:
        """Tokenize → [B, P, d]. Fully tensorized."""
        raw_features = batch["raw_features"]  # [B, P, M, d_max]
        feat_mask = batch["feat_mask"]        # [B, P, M]
        path_ids = batch["path_ids"]          # [B, P]
        has_dest = batch["has_dest"]          # [B, P]
        device = path_ids.device

        B, P, M, d_in = raw_features.shape
        d = self.channels

        # ── Feature encoding (shared MLP, z-score normalized inputs) ──
        flat_feats = raw_features.reshape(B * P * M, d_in)    # [B*P*M, d_in]
        flat_encoded = self.feat_enc(flat_feats)               # [B*P*M, d]
        encoded = flat_encoded.reshape(B, P, M, d)             # [B, P, M, d]

        # Batched attention pooling: [B, P, M, d] → [B, P, d]
        scores = (self._pool_query * encoded).sum(-1) * self._pool_scale  # [B, P, M]
        scores = scores.masked_fill(~feat_mask, float("-inf"))

        # Safe softmax: slots with ALL positions masked get uniform weights
        # (doesn't matter — they'll be replaced by null embeddings below).
        any_valid = feat_mask.any(dim=-1, keepdim=True)  # [B, P, 1]
        # Set all-masked rows to 0 before softmax to avoid NaN.
        scores = torch.where(any_valid, scores, torch.zeros_like(scores))
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # [B, P, M, 1]
        h_pooled = (weights * encoded).sum(dim=2)              # [B, P, d]

        # Replace empty slots with null embeddings.
        h_null = self._null(path_ids)  # [B, P, d]
        null_mask = ~has_dest          # [B, P]
        h_feat = torch.where(null_mask.unsqueeze(-1), h_null, h_pooled)

        # ── Other encodings ─────────────────────────────────────
        h_feat = self.ln_feat(h_feat)
        h_path = self.ln_path(self.path_enc(path_ids))
        h_hop = self.ln_hop(self.hop_enc(batch["hop_depths"]))
        h_time = self.ln_time(self.time_enc(batch["times"]))
        h_window = self.ln_window(self.window_enc(batch["window_ids"]))

        # ── Mix 5 components ────────────────────────────────────
        return self.mix(torch.cat([h_feat, h_path, h_hop, h_time, h_window], dim=-1))
