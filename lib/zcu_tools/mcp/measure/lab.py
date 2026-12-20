"""Lab declarations consumed by the measure MCP entry point."""

from collections.abc import Callable
from typing import Protocol

from zcu_tools.resources.entry.registry import ComponentRegistry


class MeasureMcpLab(Protocol):
    """Supply component registration without acquiring hardware.

    Lab descriptions and synthetic test descriptions implement this interface.
    Recipes are not declared here: recipe_run loads them by path.
    Registration failures propagate before the stdio server starts.
    """

    @property
    def register_components(self) -> Callable[[ComponentRegistry], None]:
        """Install component models, roles and schema policy in the process registry."""
        ...
