"""Driver setup and synthetic collaborators for Fluxdep session UI scenarios."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtCore import QMimeData, Qt
from qtpy.QtWidgets import QApplication
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import (
    DatabaseSearchResult,
    FitCandidate,
    ParamBounds,
    SpectrumPoints,
    TransitionPoints,
)
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.search import FluxDepSearchRuntime
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.session.adapters.qt_progress_transport import QtProgressTransport
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.gui.session.services.progress import ProgressService

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._search_result import perfect_fit_result
from tests.gui.app.fluxdep._window import close_discarding_changes

_FILE_FIELD = "fileNameEdit"


@contextmanager
def session_window(
    qapp: QApplication,
    *,
    interactive_jobs: InteractiveQueue | None = None,
    work_path: Path | None = None,
) -> Generator[ComponentDriver]:
    """Mount an offline session window with optional seeded work and preview jobs.

    Cancel this window's pending session chooser before closing. An unanswered
    chooser fails an otherwise successful scenario.
    """
    runner = BackgroundRunner()
    search_runner = BackgroundRunner()

    def submit(
        work: Callable[[], object],
        done: Callable[[object], None],
        failed: Callable[[BackgroundError], None],
    ) -> None:
        runner.submit(work, on_done=done, on_error=failed)

    ctrl = Controller(
        FluxDepState(),
        interactive_owner=QtOwnerScheduler(),
        interactive_background=(
            submit if interactive_jobs is None else interactive_jobs.submit
        ),
        search_runtime=FluxDepSearchRuntime(
            search_runner, ProgressService(QtProgressTransport())
        ),
    )
    if work_path is not None:
        ctrl.open_session(str(work_path))
    view = MainWindow(ctrl, interactive_runner=runner, search_runner=search_runner)
    view.show()
    driver = ComponentDriver(view)
    try:
        yield driver
    finally:
        pending = [
            dialog.title
            for dialog in driver.dialogs()
            if dialog.title in ("Open Fluxdep session", "Save Fluxdep session")
        ]
        for title in pending:
            driver.dialog(title).click("Cancel")
        assert runner.quiesce(timeout_ms=30_000)
        assert search_runner.quiesce(timeout_ms=30_000)
        close_discarding_changes(view)
        view.deleteLater()
        qapp.processEvents()

    if pending:
        raise AssertionError(f"Unanswered session chooser: {', '.join(pending)}")


def pick_session_path(dialog: ComponentDriver, path: Path, action: str) -> None:
    """Navigate to path through the visible file dialog and activate action."""
    clipboard = QApplication.clipboard()
    assert clipboard is not None
    previous = clipboard.mimeData()
    saved = QMimeData()
    if previous is not None:
        for mime_type in previous.formats():
            saved.setData(mime_type, previous.data(mime_type))

    def paste(text: str) -> None:
        clipboard.setText(text)
        ctrl = Qt.KeyboardModifier.ControlModifier
        dialog.press_key(Qt.Key.Key_A, object_name=_FILE_FIELD, modifiers=ctrl)
        dialog.press_key(Qt.Key.Key_V, object_name=_FILE_FIELD, modifiers=ctrl)
        assert dialog.text_input(object_name=_FILE_FIELD).text == text

    try:
        # Enter the directory before pasting the basename. An absolute filename
        # under a hidden basetemp can leave Open disabled from another directory.
        directory = str(path.parent)
        if dialog.observe(object_name="lookInCombo").text != directory:
            paste(directory)
            dialog.press_key(Qt.Key.Key_Return, object_name=_FILE_FIELD)
            assert dialog.observe(object_name="lookInCombo").text == directory
        paste(path.name)
    finally:
        if saved.formats():
            clipboard.setMimeData(saved)
        else:
            clipboard.clear()
    assert dialog.observe(action).enabled
    dialog.click(action)


def install_synthetic_search(
    monkeypatch: pytest.MonkeyPatch,
    *,
    zero_point_line: bool = False,
    next_best: FitCandidate | None = None,
) -> None:
    """Replace Search and model evaluation with deterministic point and line data."""

    def search(
        points: tuple[SpectrumPoints, ...],
        _database: str,
        _transitions: TransitionDict,
        bounds: ParamBounds,
        **_execution: object,
    ) -> DatabaseSearchResult:
        (group,) = points
        result = perfect_fit_result(group.fluxs, group.freqs, bounds)
        explained = result.explained
        if zero_point_line:
            explained = replace(
                explained,
                per_transition=(
                    *explained.per_transition,
                    TransitionPoints("transitions 0-2", 0),
                ),
            )
        return replace(result, explained=explained, next_best=next_best)

    # The executor receives only an opaque thunk, not the Search inputs used by this result.
    monkeypatch.setattr(
        "zcu_tools.gui.app.fluxdep.services.fit.search_database", search
    )
    # Show has no model port; a deterministic curve keeps the test focused on restored inputs.
    monkeypatch.setattr(
        "zcu_tools.gui.app.fluxdep.services.viz.fit_model_energies",
        lambda _params, fluxs, _transitions: np.tile(
            [0.0, 4.5, 5.0, 6.0], (fluxs.size, 1)
        ),
    )
