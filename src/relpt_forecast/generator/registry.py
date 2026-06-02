"""Generator registry with topological ordering by dependencies."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from relpt_forecast.generator.base import EntityGenerator

_REGISTRY: list[type[EntityGenerator]] = []


def register(cls: type[EntityGenerator]) -> type[EntityGenerator]:
    """Decorator to register an entity generator."""
    _REGISTRY.append(cls)
    return cls


def topological_order() -> list[type[EntityGenerator]]:
    """Return registered generators in dependency order."""
    by_name: dict[str, type[EntityGenerator]] = {g.table_name: g for g in _REGISTRY}
    visited: set[str] = set()
    order: list[type[EntityGenerator]] = []

    def _visit(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        gen_cls = by_name.get(name)
        if gen_cls is None:
            return
        for dep in gen_cls.depends_on:
            _visit(dep)
        order.append(gen_cls)

    for name in by_name:
        _visit(name)

    return order
