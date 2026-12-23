"""Process-boundary probe for Measure's real QApplication exit lifecycle."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from qtpy.QtCore import QCoreApplication, QEvent, QTimer
from qtpy.QtWidgets import QApplication
from zcu_tools.gui.app.measure.app import MeasureGuiBehavior
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.ui.main_window import MainWindow

from tests._lab import synthetic_lab
from tests.gui.app.measure._native_save_support import AnalysisSavingAdapter
from tests.gui.app.measure.ui._main_window_fakes import new_tab_button


def main(project_root: Path) -> int:
    """Return a failure with explicit stderr if Qt exit leaves a live projection."""
    app = QApplication([])
    registry = Registry()
    registry.register("saving", AnalysisSavingAdapter)
    behavior = MeasureGuiBehavior(
        synthetic_lab(registry),
        clean=True,
        project_root=str(project_root),
    )
    assembly = behavior.assemble(None)
    ctrl, window = assembly.controller, assembly.window
    if not isinstance(ctrl, Controller) or not isinstance(window, MainWindow):
        raise TypeError("Measure composition did not produce its public owners")
    behavior.before_show(assembly)
    tab_id = ctrl.tab_control.new_tab("saving")
    window.add_tab_widget(tab_id, "saving")
    window.show()
    new_tab = new_tab_button(window)
    if not new_tab.isEnabled():
        raise RuntimeError("window did not receive the initial Local projection")
    QTimer.singleShot(0, app.quit)
    app.exec()
    ctrl.control_identity.connect("agent", "after-real-qt-exit", "owner")
    late_projection = not new_tab.isEnabled()
    ctrl.abort_shutdown()
    ctrl.tab_control.close_tab(tab_id)
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    if late_projection:
        print("late authority projection after application quit", file=sys.stderr)
        return 1
    print("application quit retired authority projection")
    return 0


if __name__ == "__main__":
    try:
        code = main(Path(sys.argv[1]))
    except (RuntimeError, TypeError, ValueError, AttributeError, KeyError, OSError):
        # Report setup errors instead of invoking the GUI's blocking error box.
        traceback.print_exc()
        code = 2
    raise SystemExit(code)
