"""OperationGate — measure-gui's app-local hardware exclusion wrapper."""

from __future__ import annotations

from enum import Enum

from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.hardware_gate import RunBlocksHardwareGate
from zcu_tools.gui.session.ports import OperationConflictError

__all__ = ["OperationKind", "OperationConflictError", "OperationGate"]


class OperationKind(str, Enum):
    """Measure-gui's app-specific operation kinds."""

    RUN = "run"
    WORKFLOW = "workflow"
    STARTUP = "startup"


_RUN_KINDS = (OperationKind.RUN, OperationKind.WORKFLOW)


class OperationGate(RunBlocksHardwareGate):
    """Measure-gui hardware exclusion policy.

    The shared gate treats Run and workflow as members of the same conflict
    family. This wrapper also excludes either while the startup script runs.
    """

    def __init__(self, bus: BaseEventBus) -> None:
        super().__init__(run_kinds=_RUN_KINDS, bus=bus)

    def has_active_run(self) -> bool:
        """Whether an experiment Run or workflow holds an exclusion lease."""
        return any(self.has_active(kind) for kind in _RUN_KINDS)

    def ensure_can_start(self, kind: str, *, resource_id: str | None = None) -> None:
        """Keep startup exclusive with Run/workflow, not script hardware commands.

        Called on-owner by OperationRunner and normal Run admission. Existing
        session hardware conflicts remain unchanged; conflicts raise
        OperationConflictError before any handle or resource is allocated.
        """
        if kind in _RUN_KINDS and self.has_active(OperationKind.STARTUP):
            raise OperationConflictError(
                "Cannot start run or workflow: startup is active"
            )
        if kind == OperationKind.STARTUP and (
            self.has_active_run() or self.has_active(OperationKind.STARTUP)
        ):
            raise OperationConflictError(
                "Cannot start startup: run, workflow or startup is active"
            )
        super().ensure_can_start(kind, resource_id=resource_id)
