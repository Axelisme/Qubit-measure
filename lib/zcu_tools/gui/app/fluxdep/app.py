"""Composition root for the fluxdep-gui.

Wires State + Controller + MainWindow behind the shared GUI process runtime.
Unlike measure-gui there is no registry/role-catalog (no experiment adapters)
and no automatic session restore. Load reads raw spectra; Open and Save use
spectrums v3. Export writes a predictor v2 to the selected path.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from zcu_tools.gui.app.fluxdep.lab import FluxDepGuiLab
from zcu_tools.gui.runtime import (
    GuiAssembly,
    GuiRuntimeBehavior,
    GuiRuntimeSpec,
)
from zcu_tools.gui.session.ports import BackgroundError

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
        simulation_root: Path,
    ) -> None:
        """Bind lab spectrum classifications and the default database directory.

        simulation_root is the bundled search database directory, not an entry
        path. Construction does not open analysis data or register components.
        """
        self._experiment_types = lab.fluxdep_experiment_types
        self._simulation_root = simulation_root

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
            FluxDepState(),
            EventBus(),
            simulation_root=self._simulation_root,
            interactive_owner=owner,
            interactive_background=submit_interactive,
            search_runtime=FluxDepSearchRuntime(search_runner, search_progress),
        )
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
