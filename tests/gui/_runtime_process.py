"""Child-process scenarios for the Qt runtime's window teardown contract."""

import sys

from PyQt6 import sip
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QWidget
from zcu_tools.gui.remote.rpc_endpoint import ControlOptions
from zcu_tools.gui.runtime import (
    GuiAssembly,
    GuiRuntimeBehavior,
    GuiRuntimeSpec,
    run_gui_runtime,
)


def main(exit_path: str) -> None:
    """Run one teardown path and check Qt ownership before process exit."""
    app = QApplication([])
    window = QWidget()
    events: list[str] = []
    window.destroyed.connect(lambda: events.append("destroyed"))
    failure = RuntimeError(f"{exit_path} failed")

    class WindowBehavior(GuiRuntimeBehavior):
        spec = GuiRuntimeSpec("window-teardown", "window-teardown")

        def assemble(self, control: ControlOptions | None) -> GuiAssembly:
            return GuiAssembly(controller=object(), window=window)

        def before_show(self, assembly: GuiAssembly) -> None:
            if exit_path == "startup":
                raise failure

        def after_show(self, assembly: GuiAssembly) -> None:
            QTimer.singleShot(0, app.quit)

        def close(self, assembly: GuiAssembly | None) -> None:
            events.append("closed")
            if exit_path == "close":
                raise failure
            if exit_path == "app-deletes":
                sip.delete(window)

    try:
        try:
            status = run_gui_runtime(WindowBehavior(), None)
        except RuntimeError as exc:
            assert exit_path in {"startup", "close"}
            assert exc is failure
        else:
            assert exit_path in {"normal", "app-deletes"}
            assert status == 0

        assert QApplication.instance() is app and not sip.isdeleted(app)
        if exit_path == "close":
            assert not sip.isdeleted(window)
            assert events == ["closed"]
        else:
            assert sip.isdeleted(window)
            assert events == ["closed", "destroyed"]
    finally:
        if not sip.isdeleted(window):
            sip.delete(window)


if __name__ == "__main__":
    main(sys.argv[1])
