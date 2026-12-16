"""Lab declarations consumed by the flux-dependence GUI entry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from zcu_tools.resources.entry.registry import ComponentRegistry

    from .core import ExportPlanner
    from .state import SpecType


class FluxDepGuiLab(Protocol):
    """Run classification, component registration and writeback for Fluxdep."""

    @property
    def register_components(self) -> Callable[[ComponentRegistry], None]:
        """Install component models and roles into the process registry."""
        ...

    @property
    def fluxdep_export_planner(self) -> ExportPlanner:
        """Plan component-relative period updates from a derived dataset frame."""
        ...

    @property
    def fluxdep_experiment_types(self) -> Mapping[str, SpecType]:
        """Map native run names accepted by Skip to the default Spectrum Type."""
        ...
