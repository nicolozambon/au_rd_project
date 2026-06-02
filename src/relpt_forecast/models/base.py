"""Base entity class and FK field factory for the restaurant domain."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, ClassVar
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


def _utcnow() -> datetime:
    return datetime.now(UTC)


def fk_field(
    target_table: str,
    *,
    nullable: bool = False,
    description: str = "",
) -> Any:
    """Create a UUID field carrying FK metadata for schema discovery."""
    kwargs: dict[str, Any] = {
        "json_schema_extra": {"fk_to": target_table},
    }
    if description:
        kwargs["description"] = description
    if nullable:
        return Field(default=None, **kwargs)
    return Field(**kwargs)


class RestaurantEntity(BaseModel):
    """Base class for all restaurant domain entities."""

    model_config = ConfigDict(
        from_attributes=True,
        use_enum_values=True,
        strict=False,
    )

    _table_name: ClassVar[str | None] = None

    pk: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=_utcnow)

    @classmethod
    def __table_name__(cls) -> str:
        if cls._table_name is not None:
            return cls._table_name
        name = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", cls.__name__)
        return name.lower()
