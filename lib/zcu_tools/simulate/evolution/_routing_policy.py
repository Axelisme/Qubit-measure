"""Acquire-wide routing policy, separate from the physical input identity."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from .kernels import REGISTRY

_FAMILIES = frozenset(kernel.name for kernel in REGISTRY)


@dataclass(frozen=True)
class RoutingPolicy:
    """Normalized hard allowlist; None means no restriction."""

    families: frozenset[str] | None

    @classmethod
    def resolve(
        cls, families: Collection[str] | None, *, legacy: frozenset[str] | None = None
    ) -> RoutingPolicy:
        if families is None:
            return cls(legacy)
        requested = frozenset(families)
        if unknown := requested - _FAMILIES:
            raise ValueError(f"unknown kernel families: {sorted(unknown)}")
        # Reject ambiguous policy only while the Engine constructor also accepts families.
        if legacy is not None and requested != legacy:
            raise ValueError("families conflict with the Engine constructor allowlist")
        return cls(requested)
