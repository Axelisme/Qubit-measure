"""Child-process scenario for the dispersive shutdown contract."""

from __future__ import annotations

import logging
import sys
from logging.handlers import MemoryHandler
from pathlib import Path
from threading import Event
from unittest.mock import patch

from qtpy.QtCore import QObject, QTimer
from qtpy.QtWidgets import QApplication, QWidget
from zcu_tools.gui.app.dispersive.app import DispersiveGuiBehavior
from zcu_tools.gui.app.dispersive.ui import pipeline_panel
from zcu_tools.gui.runtime import GuiAssembly, run_gui_runtime
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner

from tests._lab import synthetic_lab
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver


def main(mode: str, log_path: Path) -> int:
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    app.lastWindowClosed.connect(lambda: app.exit(23))
    entered = Event()
    never_release = Event()

    def work() -> None:
        entered.set()
        if mode == "stuck":
            never_release.wait()

    class ScenarioRunner(BackgroundRunner):
        def __init__(self, parent: QObject | None = None) -> None:
            super().__init__(parent)
            self.submit(work, on_done=lambda _: None, on_error=lambda _: app.exit(2))

        def quiesce(self, timeout_ms: int = 5000) -> bool:
            # Keep the real runner and deadline result without waiting five seconds.
            return super().quiesce(timeout_ms=0)

    logger = logging.getLogger("zcu_tools.gui")
    logger.setLevel(logging.INFO)
    logger.addHandler(MemoryHandler(100, target=logging.FileHandler(log_path)))

    class ScenarioBehavior(DispersiveGuiBehavior):
        def after_show(self, assembly: GuiAssembly) -> None:
            window = assembly.window
            if not isinstance(window, QWidget):
                raise TypeError("Expected a Qt window")
            (runner,) = window.findChildren(ScenarioRunner)
            driver = ComponentDriver(window)

            def close() -> None:
                qt_until(entered.is_set, label="worker entered")
                if mode == "settled":
                    qt_until(runner.quiesce, label="worker completed and delivered")
                driver.close_window()

            QTimer.singleShot(0, close)

        def close(self, assembly: GuiAssembly | None) -> None:
            super().close(assembly)
            print("behavior.close reached", flush=True)
            logger.info("Dispersive behavior closed")

    with patch.object(pipeline_panel, "BackgroundRunner", ScenarioRunner):
        status = run_gui_runtime(ScenarioBehavior(synthetic_lab()), None)
    print("runtime returned")
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], Path(sys.argv[2])))
