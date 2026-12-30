"""Caller-controlled stems shared by save frontends."""

from collections.abc import Mapping
from dataclasses import dataclass

from zcu_tools.datafile import JsonObject

from .aliases import AliasValue


@dataclass(frozen=True, kw_only=True)
class SaveContext:
    """Already-captured facts available to a save_stem callback.

    name is the full GUI adapter path, notebook tag or workflow name.
    point is the historical work-point label, or None.
    roles maps captured aliases to names or ordered name lists.
    cfg holds JSON configuration values, or None when unavailable.
    Callbacks return a nonempty safe filename stem, without extension or run ID;
    SaveLayout adds the run ID and rejects invalid path segments.
    No callback may mutate the captured facts.
    """

    name: str
    point: str | None
    roles: Mapping[str, AliasValue]
    cfg: JsonObject | None


def default_save_stem(context: SaveContext) -> str:
    """Join dotted name and ordered role names.

    Flatten ordered role lists in place, join names with hyphens, and omit
    the role token when no names are bound.
    """
    names = [
        name
        for value in context.roles.values()
        for name in ([value] if isinstance(value, str) else value)
        if name
    ]
    parts = [context.name.replace("/", ".")]
    if names:
        parts.append("-".join(names))
    return "_".join(parts)
