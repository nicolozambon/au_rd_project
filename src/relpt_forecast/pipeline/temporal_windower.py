"""Temporal windowing for multi-instance FK path destinations.

THE core architectural contribution of the R&D project.

Instead of collapsing all temporal destinations into one token
(thesis approach via AttentionPool), this module partitions them
into non-overlapping time windows. Each window becomes a separate
token, preserving temporal dynamics along FK paths.

Example with 4 weekly windows and forecast origin = 2024-03-01:
    Window 0 (most recent):  2024-02-23 .. 2024-02-29  (7 days)
    Window 1:                2024-02-16 .. 2024-02-22
    Window 2:                2024-02-09 .. 2024-02-15
    Window 3 (oldest):       2024-02-02 .. 2024-02-08
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta


@dataclass(frozen=True)
class WindowConfig:
    """Configuration for temporal windowing."""

    window_size_days: int = 7
    num_windows: int = 4

    @property
    def lookback_days(self) -> int:
        return self.window_size_days * self.num_windows


@dataclass(frozen=True)
class TemporalWindow:
    """A single time window with its destination indices."""

    window_idx: int  # 0 = most recent
    start_date: date  # inclusive
    end_date: date  # exclusive
    dest_indices: list[int] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return len(self.dest_indices) == 0


class TemporalWindower:
    """Partitions multi-instance path destinations into time windows.

    Given a list of destination entities with dates and a forecast
    origin, groups them into ``num_windows`` non-overlapping windows
    of ``window_size_days`` each, ordered most-recent-first.

    Destinations with date >= forecast_origin are EXCLUDED
    (temporal leakage prevention).
    """

    def __init__(self, config: WindowConfig | None = None) -> None:
        self.config = config or WindowConfig()

    def window(
        self,
        dest_indices: list[int],
        dest_dates: list[date],
        forecast_origin: date,
    ) -> list[TemporalWindow]:
        """Partition destinations into time windows.

        Parameters
        ----------
        dest_indices : list[int]
            Indices into the destination entity list.
        dest_dates : list[date]
            Corresponding dates for each destination.
        forecast_origin : date
            The prediction date. Only destinations with
            date < forecast_origin are included.

        Returns
        -------
        list[TemporalWindow]
            ``num_windows`` windows, ordered most-recent-first.
            Empty windows have ``dest_indices = []``.
        """
        cfg = self.config
        windows: list[TemporalWindow] = []

        for w in range(cfg.num_windows):
            # Window boundaries: [start, end) — end is exclusive.
            end = forecast_origin - timedelta(days=w * cfg.window_size_days)
            start = end - timedelta(days=cfg.window_size_days)

            in_window = [
                idx
                for idx, d in zip(dest_indices, dest_dates)
                if start <= d < end and d < forecast_origin
            ]

            windows.append(TemporalWindow(
                window_idx=w,
                start_date=start,
                end_date=end,
                dest_indices=in_window,
            ))

        return windows

    def expand_path_to_windows(
        self,
        dest_indices: list[int],
        dest_dates: list[date],
        forecast_origin: date,
    ) -> list[list[int]]:
        """Convenience: return just the index lists per window.

        Returns
        -------
        list[list[int]]
            ``num_windows`` lists of destination indices.
        """
        windows = self.window(dest_indices, dest_dates, forecast_origin)
        return [w.dest_indices for w in windows]
