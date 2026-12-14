"""Lab definitions consumed by the flux-dependence GUI entry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Protocol

from zcu_tools.resources.entry.registry import ComponentRegistry

from .core import ComponentFluxProvider, ExportPlanner

if TYPE_CHECKING:
    from .state import SpecType


class FluxDepGuiLab(Protocol):
    """Component definitions and analysis policies from a lab or synthetic lab.

    Registration installs models and roles without acquiring hardware. Failures
    propagate from behavior construction, before any entry is opened.
    """

    @property
    def register_components(self) -> Callable[[ComponentRegistry], None]:
        """Install component models/roles into the process component registry."""
        ...

    @property
    def fluxdep_export_planner(self) -> ExportPlanner | None:
        """Plan detached global writes; None leaves viewing enabled but refuses export."""
        ...

    @property
    def component_flux_context_provider(self) -> ComponentFluxProvider | None:
        """Project a component frame/device choices; None refuses context-dependent work."""
        ...

    @property
    def fluxdep_experiment_types(self) -> Mapping[str, SpecType]:
        """Map native run names accepted by Skip to the default Spectrum Type."""
        ...
