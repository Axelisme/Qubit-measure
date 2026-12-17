"""Lab declarations consumed by the flux-dependence GUI entry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from zcu_tools.datafile import Container
    from zcu_tools.resources.entry.registry import ComponentRegistry

    from .core import ExportPlanner
    from .state import SpecType


@dataclass(frozen=True)
class SpectrumLoadLab:
    """The lab declarations used by the Fluxdep window's Load command.

    experiment_types maps native run names accepted by Skip to their Type.
    recorded_device reads a native run's scanned instrument, or returns None
    for a run without a recorded name.
    """

    experiment_types: Mapping[str, SpecType]
    recorded_device: Callable[[Container], str | None]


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

    @property
    def recorded_flux_device(self) -> Callable[[Container], str | None]:
        """Read the recorded scanned instrument from a native run, or return None."""
        ...
