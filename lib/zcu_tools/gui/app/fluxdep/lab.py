"""Lab declarations consumed by the flux-dependence GUI entry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .state import SpecType


class FluxDepGuiLab(Protocol):
    """Native run names accepted by the fluxdep analysis app."""

    @property
    def fluxdep_experiment_types(self) -> Mapping[str, SpecType]:
        """Map native run names accepted by Skip to the default Spectrum Type."""
        ...
