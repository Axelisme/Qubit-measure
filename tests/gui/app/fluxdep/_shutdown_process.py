"""Child-process scenario for the Fluxdep desktop shutdown contract."""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from logging.handlers import MemoryHandler
from pathlib import Path
from threading import Event
from unittest.mock import patch

from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QApplication
from zcu_tools.gui.app.analysis_project.selection import AnalysisSelection
from zcu_tools.gui.app.fluxdep.app import FluxDepGuiBehavior
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.state import SpecType
from zcu_tools.gui.app.fluxdep.ui import main_window
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.runtime import GuiAssembly, run_gui_runtime
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner

from tests._lab import synthetic_lab
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver


def main(mode: str, log_path: Path) -> int:
    """Close with an idle, stuck, or just-finished worker; retain the Qt exit code."""
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    app.lastWindowClosed.connect(lambda: app.exit(23))
    release = Event()
    started = Event()

    def work() -> None:
        started.set()
        release.wait()

    def mount_window(
        ctrl: Controller,
        *,
        experiment_types: Mapping[str, SpecType],
        interactive_runner: BackgroundRunner,
        search_runner: BackgroundRunner,
    ) -> MainWindow:
        window = MainWindow(
            ctrl,
            experiment_types=experiment_types,
            interactive_runner=interactive_runner,
            search_runner=search_runner,
            close_timeout_ms=0,
        )
        if mode != "idle":
            interactive_runner.submit(
                work, on_done=lambda _: None, on_error=lambda _: app.exit(2)
            )
        driver = ComponentDriver(window)

        def close() -> None:
            if mode != "idle":
                qt_until(started.is_set, label="worker entered")
            driver.close_window()
            if mode == "idle":
                return
            if mode == "settled":
                release.set()
                qt_until(
                    lambda: interactive_runner.quiesce(timeout_ms=0),
                    label="work settles while prompt is still open",
                )
            driver.dialog("背景工作仍在執行").click("強制關閉")

        QTimer.singleShot(0, close)
        return window

    logger = logging.getLogger("zcu_tools.gui")
    logger.setLevel(logging.INFO)
    # The last record reaches disk only on handler shutdown, not on emit.
    logger.addHandler(MemoryHandler(100, target=logging.FileHandler(log_path)))

    class CloseLoggedBehavior(FluxDepGuiBehavior):
        def close(self, assembly: GuiAssembly | None) -> None:
            super().close(assembly)
            print("behavior.close reached", flush=True)
            logger.info("Fluxdep behavior closed")

    behavior = CloseLoggedBehavior(synthetic_lab(), AnalysisSelection(log_path.parent))
    # The CLI has no timeout override. Replace only view construction to supply
    # a zero deadline and inject a blocked worker through the actual app runner.
    with patch.object(main_window, "MainWindow", mount_window):
        status = run_gui_runtime(behavior, None)
    print("runtime returned")
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], Path(sys.argv[2])))
