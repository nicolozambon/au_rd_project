"""Temporal train/val/test split utilities."""

from __future__ import annotations

from datetime import date, timedelta

from relpt_forecast.generator.config import TemporalConfig


def forecast_origins(
    split_start: date,
    split_end: date,
    lookback_days: int,
    horizons: list[int],
) -> list[date]:
    """Generate valid forecast origin dates for a split window.

    An origin is valid when:
    - There are at least ``lookback_days`` of history before it.
    - All horizon targets (origin + h) fall within the split window.

    Parameters
    ----------
    split_start : date
        First date of the split (inclusive).
    split_end : date
        Last date of the split (inclusive).
    lookback_days : int
        Required history before the origin.
    horizons : list[int]
        Forecast horizons (days ahead).

    Returns
    -------
    list[date]
        Valid forecast origin dates, in chronological order.
    """
    max_h = max(horizons)
    earliest = split_start + timedelta(days=lookback_days)
    latest = split_end - timedelta(days=max_h)
    if earliest > latest:
        return []

    origins = []
    d = earliest
    while d <= latest:
        origins.append(d)
        d += timedelta(days=1)
    return origins


def get_split_dates(
    temporal: TemporalConfig,
) -> dict[str, tuple[date, date]]:
    """Return split boundaries from the temporal config.

    Returns
    -------
    dict with keys "train", "val", "test", each mapping to
    (start_date, end_date) inclusive.
    """
    return {
        "train": (temporal.start_date, temporal.train_end),
        "val": (temporal.train_end + timedelta(days=1), temporal.val_end),
        "test": (temporal.val_end + timedelta(days=1), temporal.end_date),
    }
