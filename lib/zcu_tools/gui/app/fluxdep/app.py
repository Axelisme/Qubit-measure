"""Composition root for the fluxdep-gui.

Wires State + Controller + MainWindow behind the shared GUI process runtime.
Unlike measure-gui there is no registry/role-catalog (no experiment adapters)
and no session-restore caretaker. The tool starts by loading raw spectra or a
spectrums v2 checkpoint. Export writes an eligible predictor v2, declared global
fields and the entry analysis ledger.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from zcu_tools.gui.app.analysis_project.entry import AnalysisTarget
from zcu_tools.gui.app.analysis_project.selection import AnalysisSelection
from zcu_tools.gui.app.fluxdep.lab import FluxDepGuiLab
from zcu_tools.gui.runtime import (
    GuiAssembly,
    GuiRuntimeBehavior,
    GuiRuntimeSpec,
)
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.resources.entry.registry import component_registry

if TYPE_CHECKING:
    from zcu_tools.gui.remote.rpc_endpoint import ControlOptions


class FluxDepGuiBehavior(GuiRuntimeBehavior):
    spec = GuiRuntimeSpec(
        app_name="fluxdep",
        app_slug="fluxdep",
    )

    def __init__(
        self,
        lab: FluxDepGuiLab,
        selection: AnalysisSelection,
    ) -> None:
        """Register lab components, then open the requested entry and bind policies.

        selection supplies the project root, entry and optional component. Empty
        entry leaves the GUI unopened. AnalysisSelection construction rejects a
        component without an entry before this behavior is constructed.
        Registration and target errors propagate before window assembly.
        A None planner preserves viewing/search but refuses export. A None flux
        provider refuses operations that require component context.
        """
        lab.register_components(component_registry)
        self._export_planner = lab.fluxdep_export_planner
        self._experiment_types = lab.fluxdep_experiment_types
        self._flux_context_provider = lab.component_flux_context_provider
        self._project = AnalysisTarget.open(selection) if selection.entry else None
        self._project_root = str(selection.project_root)

    def assemble(self, control: ControlOptions | None) -> GuiAssembly:
        """Build the local controller and window on the Qt thread.

        Pass None for control. Non-None control options raise ValueError before
        assembly. Window construction errors propagate.
        """
        if control is not None:
            raise ValueError(f"{self.spec.app_name} does not support remote control")
        from zcu_tools.gui.app.fluxdep.controller import Controller
        from zcu_tools.gui.app.fluxdep.event_bus import EventBus
        from zcu_tools.gui.app.fluxdep.search import FluxDepSearchRuntime
        from zcu_tools.gui.app.fluxdep.state import FluxDepState
        from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
        from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
        from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
        from zcu_tools.gui.session.adapters.qt_progress_transport import (
            QtProgressTransport,
        )
        from zcu_tools.gui.session.services.progress import ProgressService

        owner = QtOwnerScheduler()
        runner = BackgroundRunner()
        search_runner = BackgroundRunner()
        search_transport = QtProgressTransport()
        search_progress = ProgressService(search_transport)

        def submit_interactive(
            compute: Callable[[], object],
            on_done: Callable[[object], None],
            on_error: Callable[[BackgroundError], None],
        ) -> None:
            runner.submit(compute, on_done=on_done, on_error=on_error)

        ctrl = Controller(
            FluxDepState(self._project),
            EventBus(),
            project_root=self._project_root,
            interactive_owner=owner,
            interactive_background=submit_interactive,
            search_runtime=FluxDepSearchRuntime(search_runner, search_progress),
        )
        if self._flux_context_provider is not None:
            ctrl.configure_flux_context(self._flux_context_provider)
        if self._export_planner is not None:
            ctrl.configure_export(self._export_planner)
        window = MainWindow(
            ctrl,
            experiment_types=self._experiment_types,
            interactive_runner=runner,
            search_runner=search_runner,
        )
        search_transport.setParent(window)
        return GuiAssembly(
            controller=ctrl,
            window=window,
            exit_without_finalizers=window.force_exit_pending,
        )


__all__ = ["FluxDepGuiBehavior"]
