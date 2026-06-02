"""EntityGenerator ABC and GeneratedData container."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, TypeVar
from uuid import UUID

from relpt_forecast.generator.config import RestaurantConfig
from relpt_forecast.generator.random import SeededRandom
from relpt_forecast.models.base import RestaurantEntity

T = TypeVar("T", bound=RestaurantEntity)


class GeneratedData:
    """In-memory container for all generated entities with pk/fk indexes."""

    def __init__(self) -> None:
        self._tables: dict[str, list[RestaurantEntity]] = {}
        self._pk_index: dict[str, dict[UUID, RestaurantEntity]] = {}
        self._fk_indexes: dict[str, dict[Any, list[RestaurantEntity]]] = {}

    def add(self, table: str, entity: RestaurantEntity) -> None:
        self._tables.setdefault(table, []).append(entity)
        self._pk_index.setdefault(table, {})[entity.pk] = entity
        # Invalidate fk indexes for this table on mutation.
        keys_to_drop = [k for k in self._fk_indexes if k.startswith(f"{table}.")]
        for k in keys_to_drop:
            del self._fk_indexes[k]

    def add_many(self, table: str, entities: Sequence[RestaurantEntity]) -> None:
        for e in entities:
            self.add(table, e)

    def get_all(self, table: str) -> list[RestaurantEntity]:
        return self._tables.get(table, [])

    def get_by_pk(self, table: str, pk: UUID) -> RestaurantEntity:
        return self._pk_index[table][pk]

    def get_by_fk(
        self, table: str, fk_field: str, fk_value: Any
    ) -> list[RestaurantEntity]:
        key = f"{table}.{fk_field}"
        if key not in self._fk_indexes:
            idx: dict[Any, list[RestaurantEntity]] = {}
            for e in self.get_all(table):
                val = getattr(e, fk_field, None)
                if val is not None:
                    idx.setdefault(val, []).append(e)
            self._fk_indexes[key] = idx
        return self._fk_indexes.get(key, {}).get(fk_value, [])

    def sample(self, table: str, rng: SeededRandom, k: int) -> list[RestaurantEntity]:
        items = self.get_all(table)
        return rng.sample(items, min(k, len(items)))

    def filter(
        self, table: str, predicate: Callable[[Any], bool]
    ) -> list[RestaurantEntity]:
        return [e for e in self.get_all(table) if predicate(e)]

    def count(self, table: str) -> int:
        return len(self._tables.get(table, []))

    def tables(self) -> list[str]:
        return list(self._tables.keys())


class EntityGenerator(ABC):
    """Base class for all entity generators."""

    table_name: str
    depends_on: tuple[str, ...] = ()

    def __init__(self, config: RestaurantConfig, rng: SeededRandom) -> None:
        self.config = config
        self.rng = rng.fork(self.table_name)

    @abstractmethod
    def generate(self, data: GeneratedData) -> None:
        """Generate entities and add them to *data*."""
