"""Composition root for the fluxdep-gui.

Wires State + Controller + MainWindow behind the shared GUI process runtime.
There are no experiment adapters or automatic session restore. Load reads raw
spectra; Open and Save use spectrums v3. Export writes a predictor at the
selected path, with optional writeback to an existing entry.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from zcu_tools.gui.app.fluxdep.lab import FluxDepGuiLab, SpectrumLoadLab
from zcu_tools.gui.runtime import (
    GuiAssembly,
    GuiRuntimeBehavior,
    GuiRuntimeSpec,
)
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.resources.entry.registry import component_registry

if TYPE_CHECKING:
    from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
    from zcu_tools.gui.remote.rpc_endpoint import ControlOptions


class FluxDepGuiBehavior(GuiRuntimeBehavior):
    spec = GuiRuntimeSpec(
        app_name="fluxdep",
        app_slug="fluxdep",
    )

    def __init__(
        self,
        lab: FluxDepGuiLab,
        simulation_root: Path,
    ) -> None:
        """Register lab components and bind the app's run and export policies.

        simulation_root is the bundled search database directory, not an entry
        path. Registration failures propagate; no entry is opened.
        """
        lab.register_components(component_registry)
        self._load_lab = SpectrumLoadLab(
            lab.fluxdep_experiment_types, lab.recorded_flux_device
        )
        self._export_planner = lab.fluxdep_export_planner
        self._simulation_root = simulation_root
        self._window: MainWindow | None = None

    def assemble(self, control: ControlOptions | None) -> GuiAssembly:
        """Build the local controller and window on the Qt thread.

        Pass None for control. Non-None control options raise ValueError before
        assembly. Window construction errors propagate.
        """
        if control is not None:
            raise ValueError(f"{self.spec.app_name} does not support remote control")
        from zcu_tools.gui.app.fluxdep.controller import Controller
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
            FluxDepState(),
            simulation_root=self._simulation_root,
            interactive_owner=owner,
            interactive_background=submit_interactive,
            search_runtime=FluxDepSearchRuntime(search_runner, search_progress),
            export_planner=self._export_planner,
        )
        window = MainWindow(
            ctrl,
            load_lab=self._load_lab,
            interactive_runner=runner,
            search_runner=search_runner,
        )
        self._window = window
        search_transport.setParent(window)
        return GuiAssembly(
            controller=ctrl,
            window=window,
            exit_without_finalizers=window.force_exit_pending,
        )

    def close(self, assembly: GuiAssembly | None) -> None:
        """Retire window callbacks, including on startup failure, without draining."""
        del assembly
        if self._window is not None:
            self._window.dispose()
            self._window = None


__all__ = ["FluxDepGuiBehavior"]
