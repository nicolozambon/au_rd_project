"""Multi-horizon forecasting head."""

from __future__ import annotations

import torch
import torch.nn as nn


class ForecastHead(nn.Module):
    """Direct multi-horizon output head.

    Produces one prediction per horizon from the entity representation.

    Parameters
    ----------
    channels : int
        Input dimensionality (d).
    num_horizons : int
        Number of forecast horizons (H).
    dropout : float
        Dropout rate.
    """

    def __init__(self, channels: int, num_horizons: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_horizons),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """[B, d] → [B, H]."""
        return self.head(h)
