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

    family: a production family name other than gate_cache.
    check_guard: True runs the accuracy guard; False requests skipping only
    that check. Preconditions and required playback products still apply.
    Families with a separable accuracy guard currently still run that guard.
    """

    family: str
    check_guard: bool = True


@dataclass(frozen=True)
class RoutingPolicy:
    """Normalized hard allowlist and immutable, order-independent segment instructions."""

    families: frozenset[str] | None
    routes: frozenset[tuple[RowKey, Use]] = frozenset()

    @classmethod
    def resolve(
        cls,
        families: Collection[str] | None,
        *,
        legacy: frozenset[str] | None = None,
        routes: Mapping[RowKey, Use] | None = None,
    ) -> RoutingPolicy:
        allowed = _allowlist(families, legacy)
        for key, use in (routes or {}).items():
            if use.family not in _FAMILIES:
                raise ValueError(f"{key}: unknown kernel family {use.family!r}")
            if use.family == "gate_cache":
                raise ValueError("gate_cache does not support per-segment routing")
            if allowed is not None and use.family not in allowed:
                raise ValueError(
                    f"{key}: {use.family!r} is outside the family allowlist"
                )
        return cls(allowed, frozenset((routes or {}).items()))


def _allowlist(
    families: Collection[str] | None, legacy: frozenset[str] | None
) -> frozenset[str] | None:
    if families is None:
        return legacy
    requested = frozenset(families)
    if unknown := requested - _FAMILIES:
        raise ValueError(f"unknown kernel families: {sorted(unknown)}")
    # Reject ambiguous policy only while the Engine constructor also accepts families.
    if legacy is not None and requested != legacy:
        raise ValueError("families conflict with the Engine constructor allowlist")
    return requested
