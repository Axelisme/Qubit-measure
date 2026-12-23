"""Acquire-wide routing policy, separate from the physical input identity."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from ._inspection import RowKey
from .kernel import Kernel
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

    def can_prefilter_single_gate(self, kernels: Mapping[str, Kernel]) -> bool:
        """Use price bounds only with the default order and production fallbacks."""
        # Sambe can refuse a row. The production chain still has DOP853,
        # which accepts every valid row; replacement kernels need not.
        return (
            self.families is None
            and not self.routes
            and all(kernels.get(kernel.name) is kernel for kernel in REGISTRY)
        )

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
