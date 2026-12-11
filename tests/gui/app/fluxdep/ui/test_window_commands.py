"""Fluxdep window file choosers and pending search controls."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtWidgets import QApplication, QDialog, QLineEdit, QPushButton
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import ParamBounds, SearchCancelled
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.search import FluxDepSearchRuntime
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.session.adapters.qt_progress_transport import QtProgressTransport
from zcu_tools.gui.session.services.progress import ProgressService

from tests.gui.app.fluxdep._window import (
    choose_file,
    command,
    fit_panel,
    fit_stage_status,
    named,
    open_chooser,
    show_page,
)


def button(widget, text):
    return next(b for b in widget.findChildren(QPushButton) if b.text() == text)


@pytest.fixture
def window(qapp, cross_controller):
    view = MainWindow(cross_controller)
    view.show()
    yield view, cross_controller
    view.close()
    view.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("owner", ["load", "export", "result"])
@pytest.mark.parametrize("cancel", [False, True])
def test_local_chooser_preserves_path_and_cancel_contract(
    window, tmp_path, spectrum_hdf5, owner, cancel, fluxonium_entry
):
    view, ctrl = window
    ctrl.setup_project(str(fluxonium_entry.result_path.parent.parent), "synthetic")
    target = tmp_path / "chosen.hdf5"
    if owner == "result":
        target = tmp_path
    elif owner != "export":
        target = Path(spectrum_hdf5[0])
    name = {"load": "fluxdep.spectrum.add", "export": "fluxdep.spectra.export"}
    command(view, name.get(owner, "fluxdep.project")).click()
    container = QApplication.activeModalWidget()
    assert isinstance(container, QDialog)
    edits = container.findChildren(QLineEdit)
    before = [edit.text() for edit in edits]
    browse_buttons = [
        b for b in container.findChildren(QPushButton) if b.text() == "Browse…"
    ]
    choose_file(
        target,
        browse_buttons[0].click,
        cancel=cancel,
    )
    after = [edit.text() for edit in edits]
    if cancel:
        assert after == before
    else:
        assert str(target) in after
        if owner == "load":
            assert button(container, "OK").isEnabled()
    assert target.exists() == (owner != "export")
    container.reject()


@pytest.mark.parametrize("cancel", [False, True])
def test_search_db_chooser_is_non_blocking(window, search_database_hdf5, cancel):
    view, ctrl = window
    # A published Filter unlocks Search, whose form holds Browse….
    ctrl.set_selection(np.ones(4, dtype=np.bool_))
    show_page(view, "fit")
    panel = fit_panel(view)
    assert panel is not None
    panel.show_tab("search")
    field = named(panel, QLineEdit, "fluxdep.fit.search_db")
    before = field.text()
    chooser = open_chooser(button(panel, "Browse…").click)
    try:
        if cancel:
            chooser.reject()
            assert field.text() == before
        else:
            chooser.selectFile(search_database_hdf5)
            chooser.accept()
            assert field.text() == search_database_hdf5
        assert QApplication.activeModalWidget() is None
    finally:
        if QApplication.activeModalWidget() is chooser:
            chooser.reject()


class DeferredSearch:
    """Hold a worker until the test requests native cooperative cancellation."""

    def __init__(self):
        self.work: Callable[[], object] | None = None
        self.error: Callable[[Exception], None] | None = None

    def submit(self, work, *, run_in_pool, on_done, on_error):
        self.work, self.error = work, on_error

    def complete_cancel(self):
        assert self.work is not None and self.error is not None
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            pytest.raises(SearchCancelled) as caught,
        ):
            pool.submit(self.work).result()
        self.error(caught.value)


@pytest.fixture
def pending_window(qapp, cross_controller, search_database_hdf5):
    background = DeferredSearch()
    ctrl = Controller(
        cross_controller.state,
        search_runtime=FluxDepSearchRuntime(
            background, ProgressService(QtProgressTransport())
        ),
    )
    # A published Filter unlocks Search.
    ctrl.set_selection(np.ones(4, dtype=np.bool_))
    ctrl.set_fit_params(
        search_database_hdf5,
        ParamBounds(EJ=(2, 15), EC=(0.2, 2), EL=(0.1, 2)),
        TransitionDict({"transitions": [(0, 1)]}),
        None,
        None,
    )
    view = MainWindow(ctrl)
    view.show()
    show_page(view, "fit")
    panel = fit_panel(view)
    assert panel is not None
    panel.show_tab("search")
    token = ctrl.search.start()
    yield ctrl, panel, background, token
    if ctrl.search.active_token is not None:
        ctrl.search.cancel(token)
        background.complete_cancel()
    view.close()
    view.deleteLater()
    qapp.processEvents()


def test_a_pending_search_cancel_ignores_the_search_stage_lock(pending_window):
    ctrl, panel, background, token = pending_window
    cancel = named(panel, QPushButton, "fluxdep.fit.cancel")
    search = named(panel, QPushButton, "fluxdep.fit.search")
    db_edit = named(panel, QLineEdit, "fluxdep.fit.search_db")
    assert cancel.isEnabled()
    # Opening a Filter draft leaves the current Search stage shown.
    ctrl.interactive.begin_cross_selection()
    # Search is locked under the draft: it stays shown with its form and
    # Search disabled, while the running search can still be cancelled.
    assert panel.current_tab == "search"
    assert fit_stage_status(panel, "search") == "locked"
    assert not db_edit.isEnabled() and not search.isEnabled()
    assert cancel.isEnabled()
    cancel.click()
    background.complete_cancel()
    outcome = ctrl.search.outcome(token)
    assert outcome is not None and outcome.status == "cancelled"
    assert not cancel.isEnabled()
    ctrl.interactive.cancel_selection()
    assert not cancel.isEnabled() and search.isEnabled()
