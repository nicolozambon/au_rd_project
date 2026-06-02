"""Restaurant schema definition and path enumeration via relpt.

Bridges the restaurant domain models to relpt's path enumeration.
Defines FK edges, enumerates paths, and classifies them as static
or temporal for the windowed forecasting pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

from relpt.paths import EdgeInfo, PathSpec, enumerate_paths

# ── FK edges in the restaurant schema ──────────────────────────

RESTAURANT_EDGES: list[EdgeInfo] = [
    # Hop 1 from restaurant.
    EdgeInfo("restaurant", "region", "region_pk"),
    EdgeInfo("promotion", "restaurant", "restaurant_pk"),
    EdgeInfo("staff_assignment", "restaurant", "restaurant_pk"),
    EdgeInfo("daily_sales", "restaurant", "restaurant_pk"),
    # Hop 2.
    EdgeInfo("region", "country", "country_pk"),
    EdgeInfo("daily_sales", "menu_item", "menu_item_pk"),
    EdgeInfo("promotion", "campaign", "campaign_pk"),
    EdgeInfo("staff_assignment", "employee", "employee_pk"),
    # Hop 3.
    EdgeInfo("menu_item", "category", "category_pk"),
    EdgeInfo("menu_item", "supplier", "primary_supplier_pk"),
    EdgeInfo("supplier", "region", "region_pk"),
]

SEED_TYPE = "restaurant"


# ── Path classification ────────────────────────────────────────


@dataclass(frozen=True)
class ClassifiedPath:
    """A relpt PathSpec with temporal/static classification."""

    spec: PathSpec
    is_temporal: bool  # True for multi-instance reverse paths with time

    @property
    def path_id(self) -> int:
        return self.spec.path_id

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def dst_type(self) -> str:
        return self.spec.dst_type

    @property
    def depth(self) -> int:
        return self.spec.depth

    @property
    def multi_instance(self) -> bool:
        return self.spec.multi_instance


def enumerate_restaurant_paths(
    max_depth: int = 3,
) -> tuple[list[ClassifiedPath], dict[str, tuple[str, str]]]:
    """Enumerate and classify FK paths from the restaurant seed.

    Filters out circular paths (depth-2 paths back to the seed type)
    which carry no useful information.

    Returns
    -------
    paths : list[ClassifiedPath]
        Classified paths (static or temporal).
    reverse_registry : dict[str, tuple[str, str]]
        Reverse-edge registry from relpt.
    """
    raw_paths, reverse_registry = enumerate_paths(
        RESTAURANT_EDGES, seed_type=SEED_TYPE, max_depth=max_depth,
    )

    # Filter out circular paths back to seed at any depth.
    useful = [p for p in raw_paths if not (p.depth > 0 and p.dst_type == SEED_TYPE)]

    # Classify: multi-instance reverse paths are temporal.
    # Static paths are self (depth 0) and forward FK (depth 1, non-multi).
    classified = []
    for p in useful:
        is_temporal = p.multi_instance
        classified.append(ClassifiedPath(spec=p, is_temporal=is_temporal))

    return classified, reverse_registry
