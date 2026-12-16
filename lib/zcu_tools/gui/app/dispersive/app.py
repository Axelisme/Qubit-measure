"""Composition root for the dispersive-fit-gui.

Wires State + Controller + MainWindow behind the shared GUI process runtime. Like
fluxdep-gui there is no registry/role-catalog and no session-restore caretaker:
the tool starts with no predictor or one-tone data. Export writes to a chosen
path and can update the selected component's global ext.g and ext.bare_rf in GHz.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from zcu_tools.gui.app.dispersive.lab import DispersiveGuiLab
from zcu_tools.gui.runtime import (
    GuiAssembly,
    GuiRuntimeBehavior,
    GuiRuntimeSpec,
)
from zcu_tools.resources.entry.registry import component_registry

if TYPE_CHECKING:
    from zcu_tools.gui.remote.rpc_endpoint import ControlOptions


class DispersiveGuiBehavior(GuiRuntimeBehavior):
    spec = GuiRuntimeSpec(
        app_name="dispersive",
        app_slug="dispersive",
    )

    def __init__(self, lab: DispersiveGuiLab) -> None:
        """Register lab component kinds and retain native experiment names.

        Registration errors propagate before window assembly. No entry is opened.
        """
        lab.register_components(component_registry)
        self._experiments = lab.dispersive_experiments

    def assemble(self, control: ControlOptions | None) -> GuiAssembly:
        """Build the local controller and window on the Qt thread.

        Pass None for control. Non-None control options raise ValueError before
        assembly. Window construction errors propagate.
        """
        if control is not None:
            raise ValueError(f"{self.spec.app_name} does not support remote control")
        from zcu_tools.gui.app.dispersive.controller import Controller
        from zcu_tools.gui.app.dispersive.state import DispersiveState
        from zcu_tools.gui.app.dispersive.ui.main_window import MainWindow

        ctrl = Controller(DispersiveState())
        window = MainWindow(ctrl, experiments=self._experiments)
        return GuiAssembly(
            controller=ctrl,
            window=window,
            exit_without_finalizers=window.force_exit_pending,
        )


__all__ = ["DispersiveGuiBehavior"]
