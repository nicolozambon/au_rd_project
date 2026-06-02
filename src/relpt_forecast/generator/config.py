"""Configuration for synthetic restaurant chain generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class ChainProfile:
    """Describes the restaurant chain's scale."""

    name: str = "TastyBites"
    num_regions: int = 5
    num_restaurants: int = 40
    num_menu_items: int = 25


@dataclass(frozen=True)
class TemporalConfig:
    """Time range for data generation."""

    start_date: date = field(default_factory=lambda: date(2022, 1, 1))
    end_date: date = field(default_factory=lambda: date(2024, 12, 31))

    # Temporal split boundaries (absolute dates).
    train_end: date = field(default_factory=lambda: date(2024, 6, 30))
    val_end: date = field(default_factory=lambda: date(2024, 9, 30))
    # test: val_end+1 .. end_date


@dataclass(frozen=True)
class SignalConfig:
    """Multiplicative signal strengths for the DailySalesGenerator.

    Each factor is a relative amplitude.  Setting a factor to 0
    disables the signal — useful for ablation.
    """

    base_revenue_per_seat: float = 15.0
    trend_annual_pct: float = 0.05
    dow_amplitude: float = 0.30
    seasonality_amplitude: float = 0.15
    type_seasonality_amplitude: float = 0.20
    regional_income_effect: float = 0.30
    promotion_effect: float = 1.0
    staffing_effect: float = 0.25
    menu_mix_effect: float = 0.10
    noise_std: float = 0.08


@dataclass(frozen=True)
class RestaurantConfig:
    """Top-level configuration for the synthetic dataset."""

    seed: int = 42
    chain: ChainProfile = field(default_factory=ChainProfile)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
