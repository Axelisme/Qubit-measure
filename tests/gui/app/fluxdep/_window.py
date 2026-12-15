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
from qtpy.QtCore import QMetaObject, QPoint, Qt, QTimer
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QLabel,
    QPushButton,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QWidget,
)
from zcu_tools.gui.app.fluxdep.ui.analyze_panel import AnalyzePanelWidget

from tests.gui._user_input import ComponentDriver

SPECTRUM_CHOICE = "fluxdep.spectrum.select"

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


def project_label(window: QWidget) -> QLabel:
    """The top-bar label that names the current project."""
    found = window.findChild(QLabel, "fluxdep.session.project")
    assert found is not None, "missing project label"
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


def column_tops(root: QWidget, actions: list[str]) -> list[int]:
    """Top y of each named picker control within a shown root, in given order."""
    return [
        picker_control(root, action, QWidget).mapTo(root, QPoint(0, 0)).y()
        for action in actions
    ]


def unlabelled_inputs(root: QWidget) -> list[str]:
    """objectNames of sliders and drop-downs that no QLabel names as its buddy."""
    named = [label.buddy() for label in root.findChildren(QLabel)]
    return [
        control.objectName()
        for control in root.findChildren(QWidget)
        if isinstance(control, (QSlider, QComboBox))
        and not any(buddy is control for buddy in named)
    ]


SpectrumStage = Literal["align", "sample"]


def stage_button(root: QWidget, stage: SpectrumStage) -> QPushButton:
    """The Spectra stage-bar button fluxdep.stage.<stage> under root."""
    found = root.findChild(QPushButton, f"fluxdep.stage.{stage}")
    assert found is not None, f"missing stage {stage!r}"
    return found


def stage_status(root: QWidget, stage: SpectrumStage) -> str:
    """Return the status projected by a Spectra stage button."""
    status = stage_button(root, stage).property("stage_status")
    assert isinstance(status, str), f"stage {stage!r} shows no status"
    return status


def current_stage(root: QWidget) -> SpectrumStage | None:
    """The Spectra stage whose picker the editing area shows, else None."""
    shown: list[SpectrumStage] = [
        stage for stage in ("align", "sample") if stage_button(root, stage).isChecked()
    ]
    assert len(shown) <= 1, f"stages {shown} are all marked current"
    return shown[0] if shown else None


FitStage = Literal["filter", "search", "show"]


def fit_stage_button(root: QWidget, stage: FitStage) -> QPushButton:
    """The Fit stage-bar button fluxdep.fit.stage.<stage> under root."""
    found = root.findChild(QPushButton, f"fluxdep.fit.stage.{stage}")
    assert found is not None, f"missing Fit stage {stage!r}"
    return found


def fit_stage_status(root: QWidget, stage: FitStage) -> str:
    """Return the status projected by a Fit stage button."""
    status = fit_stage_button(root, stage).property("stage_status")
    assert isinstance(status, str), f"Fit stage {stage!r} shows no status"
    return status


def click_fit_stage(root: QWidget, stage: FitStage) -> None:
    """Click a Fit stage the way a user does; a locked stage fails the call."""
    button = fit_stage_button(root, stage)
    assert button.isEnabled(), f"Fit stage {stage!r} is locked"
    button.click()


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


def open_chooser(activate: Callable[[], None]) -> QFileDialog:
    """Run activate() and return the non-blocking file chooser it left open.

    A chooser that blocks activate() in a nested modal loop is rejected so the
    test cannot hang, and the call fails. The returned chooser is the active
    modal widget, presented without the native dialog; the caller accepts or
    rejects it.
    """
    blocked: list[str] = []

    def reject_blocking() -> None:
        chooser = QApplication.activeModalWidget()
        if isinstance(chooser, QDialog):
            blocked.append(chooser.windowTitle())
            chooser.reject()

    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(reject_blocking)
    guard.start(0)
    activate()
    guard.stop()
    assert not blocked, f"the chooser {blocked[0]!r} blocked its caller"
    chooser = QApplication.activeModalWidget()
    assert isinstance(chooser, QFileDialog), "activate() must open a file chooser"
    assert chooser.testOption(QFileDialog.Option.DontUseNativeDialog)
    return chooser
