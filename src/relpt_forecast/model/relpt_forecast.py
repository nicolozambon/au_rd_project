"""RelPT-Forecast: faithful to RelPT paper + temporal windowing.

Uses relpt components: FeatureEncoder, AttentionPool, LocalAttention.
Adds: WindowPositionEncoder (5th element), ForecastHead.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from relpt.attention import LocalAttention

from relpt_forecast.model.forecast_head import ForecastHead
from relpt_forecast.model.tokenizer import ForecastTokenizer


class RelPTForecast(nn.Module):
    """Relational Path Transformer for multi-horizon forecasting."""

    def __init__(
        self,
        feat_dim: int,
        channels: int = 64,
        num_paths: int = 9,
        num_horizons: int = 4,
        num_layers: int = 2,
        num_heads: int = 2,
        max_depth: int = 2,
        max_windows: int = 4,
        ff_dropout: float = 0.3,
        attn_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.channels = channels

        self.tokenizer = ForecastTokenizer(
            feat_dim=feat_dim,
            channels=channels,
            num_paths=num_paths,
            max_depth=max_depth,
            max_windows=max_windows,
        )

        self.backbone = LocalAttention(
            dim=channels,
            num_layers=num_layers,
            num_heads=num_heads,
            ff_dropout=ff_dropout,
            attn_dropout=attn_dropout,
        )
        self.ln = nn.LayerNorm(channels)

        self.head = ForecastHead(
            channels=channels,
            num_horizons=num_horizons,
            dropout=ff_dropout,
        )

    def forward(self, batch: dict[str, Any]) -> torch.Tensor:
        """Tokenize → attend → forecast. Returns z-score predictions [B, H]."""
        tokens = self.tokenizer(batch)  # [B, P(+C), d]
        h = self.ln(self.backbone(tokens))  # [B, d]
        return self.head(h)  # [B, H]

    def __repr__(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        return f"RelPTForecast(d={self.channels}, params={total:,})"
