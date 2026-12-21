"""Acquire-wide routing policy, separate from the physical input identity."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from ._inspection import RowKey
from .kernels import REGISTRY

_FAMILIES = frozenset(kernel.name for kernel in REGISTRY)


@dataclass(frozen=True)
class Use:
    """Select one production family for a segment instead of the default candidate order.

    family: a production family name.
    check_guard: True runs the accuracy guard; False requests skipping only
    that check. Preconditions and required playback products still apply.
    Accuracy refusals can still execute this family when its prerequisites hold.
    """

    family: str
    check_guard: bool = True


@dataclass(frozen=True)
class RoutingPolicy:
    """Normalized hard allowlist and immutable, order-independent segment instructions."""

    families: frozenset[str] | None
    routes: frozenset[tuple[RowKey, Use]] = frozenset()

    @property
    def is_default(self) -> bool:
        """Return whether neither a family allowlist nor a segment override applies."""
        return self.families is None and not self.routes

    @classmethod
    def resolve(
        cls,
        families: Collection[str] | None,
        *,
        routes: Mapping[RowKey, Use] | None = None,
    ) -> RoutingPolicy:
        allowed = _allowlist(families)
        for key, use in (routes or {}).items():
            if use.family not in _FAMILIES:
                raise ValueError(f"{key}: unknown kernel family {use.family!r}")
            if allowed is not None and use.family not in allowed:
                raise ValueError(
                    f"{key}: {use.family!r} is outside the family allowlist"
                )
        return cls(allowed, frozenset((routes or {}).items()))


def _allowlist(families: Collection[str] | None) -> frozenset[str] | None:
    if families is None:
        return None
    requested = frozenset(families)
    if unknown := requested - _FAMILIES:
        raise ValueError(f"unknown kernel families: {sorted(unknown)}")
    return requested
