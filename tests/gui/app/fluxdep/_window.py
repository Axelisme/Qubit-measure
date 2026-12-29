"""Public Qt seams of the fluxdep MainWindow, its pickers and Fit page, by objectName.

UI tests use these helpers instead of button text or private attributes.
Each lookup asserts that the seam exists, so a missing seam fails as an
assertion rather than as an attribute error.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypeVar

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtCore import QMetaObject, Qt, QTimer
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QWidget,
)
from zcu_tools.gui.app.fluxdep.ui.analyze_panel import AnalyzePanelWidget

from tests.gui._user_input import ComponentDriver

SPECTRUM_CHOICE = "fluxdep.spectrum.select"

# The first detector run in an empty Numba cache compiles for up to a minute when
# all xdist workers do it at once. Waits on real workers use this as a hang guard.
COLD_COMPILE_MS = 120_000

Page = Literal["spectra", "fit"]
W = TypeVar("W", bound=QWidget)


def close_discarding_changes(window: QWidget) -> None:
    """Close a Fluxdep test window without saving; its workers must have drained."""
    driver = ComponentDriver(window)
    window.close()
    if any(dialog.title == "Unsaved changes" for dialog in driver.dialogs()):
        driver.dialog("Unsaved changes").click("Don't save")
    assert not window.isVisible()


def named(root: QWidget, kind: type[W], name: str) -> W:
    """The descendant of root of type kind whose objectName is name."""
    found = root.findChild(kind, name)
    assert found is not None, f"missing {kind.__name__} {name!r}"
    return found


def command(window: QWidget, name: str) -> QPushButton:
    """The window command button whose objectName is name."""
    found = window.findChild(QPushButton, name)
    assert found is not None, f"missing command {name!r}"
    return found


def pages(window: QWidget) -> QTabWidget:
    """The main-area tabs that hold the Spectra and Fit pages."""
    found = window.findChild(QTabWidget, "fluxdep.pages")
    assert found is not None, "missing page tabs"
    return found


def page(window: QWidget, name: Page) -> QWidget:
    """The Spectra or Fit page widget."""
    found = window.findChild(QWidget, f"fluxdep.page.{name}")
    assert found is not None, f"missing {name} page"
    return found


def show_page(window: QWidget, name: Page) -> None:
    """Select a page the way a user clicks its tab."""
    pages(window).setCurrentWidget(page(window, name))


def current_page(window: QWidget) -> Page:
    """The page the window currently shows."""
    shown = pages(window).currentWidget()
    assert shown is not None
    if shown is page(window, "fit"):
        return "fit"
    assert shown is page(window, "spectra")
    return "spectra"


def editor(window: QWidget) -> QWidget:
    """The widget the Spectra page editing area currently shows."""
    stack = window.findChild(QStackedWidget, "fluxdep.editor")
    assert stack is not None, "missing editing area"
    shown = stack.currentWidget()
    assert shown is not None
    return shown


def fit_panel(window: QWidget) -> AnalyzePanelWidget | None:
    """The analysis panel hosted by the Fit page, or None before first use."""
    return page(window, "fit").findChild(AnalyzePanelWidget)


def picker_control[W: QWidget](root: QWidget, action: str, kind: type[W]) -> W:
    """The picker control fluxdep.picker.<action> of the given Qt type."""
    found = root.findChild(kind, f"fluxdep.picker.{action}")
    assert found is not None, f"missing picker control {action!r}"
    return found


def picker_button(root: QWidget, action: str) -> QPushButton:
    """The picker button fluxdep.picker.<action> under root."""
    return picker_control(root, action, QPushButton)


def show_canvas(root: QWidget) -> FigureCanvasQTAgg:
    """The Show stage's figure canvas, fluxdep.show.canvas."""
    found = root.findChild(FigureCanvasQTAgg, "fluxdep.show.canvas")
    assert found is not None, "missing Show canvas"
    return found


def choose_file(path: Path | str, activate: Callable[[], None], *, cancel=False):
    """Accept or cancel the real Local file chooser that activate() opens."""
    errors: list[Exception] = []
    seen: list[str] = []

    def respond() -> None:
        chooser = QApplication.activeModalWidget()
        try:
            assert isinstance(chooser, QFileDialog)
            seen.append(chooser.windowTitle())
            chooser.selectFile(str(path))
            QMetaObject.invokeMethod(
                chooser,
                "reject" if cancel else "accept",
                Qt.ConnectionType.DirectConnection,
            )
        except (AssertionError, RuntimeError, TypeError) as exc:
            errors.append(exc)
            if isinstance(chooser, QDialog):
                chooser.reject()

    def abort() -> None:
        chooser = QApplication.activeModalWidget()
        errors.append(AssertionError("Static chooser did not finish within 2 seconds"))
        if isinstance(chooser, QDialog):
            chooser.reject()

    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(abort)
    timeout.start(2000)
    QTimer.singleShot(0, respond)
    activate()
    timeout.stop()
    if errors:
        raise errors[0]
    assert seen, "The action must present a real modal file chooser"
