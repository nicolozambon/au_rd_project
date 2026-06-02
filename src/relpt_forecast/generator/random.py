"""Reproducible random utilities wrapping stdlib random + numpy."""

from __future__ import annotations

import random as _random
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from typing import TypeVar
from uuid import UUID

import numpy as np

T = TypeVar("T")


class SeededRandom:
    """Deterministic RNG with convenience distributions."""

    def __init__(self, seed: int) -> None:
        self._seed = seed
        self._rng = _random.Random(seed)
        self._np_rng = np.random.Generator(np.random.PCG64(seed))

    # -- uuid -----------------------------------------------------------------

    def uuid(self) -> UUID:
        return UUID(int=self._rng.getrandbits(128), version=4)

    # -- standard operations --------------------------------------------------

    def choice(self, seq: Sequence[T]) -> T:
        return self._rng.choice(seq)

    def choices(
        self, seq: Sequence[T], *, k: int = 1, weights: Sequence[float] | None = None
    ) -> list[T]:
        return self._rng.choices(seq, weights=weights, k=k)

    def sample(self, seq: Sequence[T], k: int) -> list[T]:
        return self._rng.sample(list(seq), k)

    def randint(self, a: int, b: int) -> int:
        return self._rng.randint(a, b)

    def uniform(self, a: float, b: float) -> float:
        return self._rng.uniform(a, b)

    def random(self) -> float:
        return self._rng.random()

    def shuffle(self, seq: list[T]) -> None:
        self._rng.shuffle(seq)

    def gauss(self, mu: float, sigma: float) -> float:
        return self._rng.gauss(mu, sigma)

    # -- distributions --------------------------------------------------------

    def power_law_index(self, n: int, alpha: float = 1.5) -> int:
        weights = [1.0 / ((i + 1) ** alpha) for i in range(n)]
        total = sum(weights)
        r = self._rng.random() * total
        cumulative = 0.0
        for i, w in enumerate(weights):
            cumulative += w
            if r <= cumulative:
                return i
        return n - 1

    def weighted_index(self, weights: Sequence[float]) -> int:
        total = sum(weights)
        r = self._rng.random() * total
        cumulative = 0.0
        for i, w in enumerate(weights):
            cumulative += w
            if r <= cumulative:
                return i
        return len(weights) - 1

    # -- temporal helpers -----------------------------------------------------

    def random_date_in_range(self, start: date, end: date) -> date:
        delta = (end - start).days
        if delta <= 0:
            return start
        return start + timedelta(days=self._rng.randint(0, delta))

    def business_hour_timestamp(self, date_val: date) -> datetime:
        hour = self._rng.randint(8, 22)
        minute = self._rng.randint(0, 59)
        return datetime.combine(date_val, time(hour, minute), tzinfo=UTC)

    # -- forking --------------------------------------------------------------

    def fork(self, suffix: str) -> SeededRandom:
        child_seed = hash((self._seed, suffix)) & 0xFFFFFFFF
        return SeededRandom(child_seed)
