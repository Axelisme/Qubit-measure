"""Fluxdep close admission, drain and user decisions through the Qt window."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from threading import Event

import pytest
from qtpy import QtCore
from qtpy.QtCore import QCoreApplication, QTimer
from qtpy.QtGui import QCloseEvent
from qtpy.QtWidgets import QApplication, QDialog
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionInputs,
    CrossSelectionState,
)
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import ParamBounds, SearchCancelled
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.search import FluxDepSearchRuntime
from zcu_tools.gui.app.fluxdep.ui.interactive import selector
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.session.adapters.qt_progress_transport import QtProgressTransport
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.gui.session.services.progress import ProgressService

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._search_result import perfect_fit_result
from tests.gui.app.fluxdep._window import close_discarding_changes
from tests.gui.widgets.form._clock import Clock

_WAITING = "正在等待背景工作…"
_TIMEOUT = "背景工作仍在執行"
_RETRY = "再等一下"
_FORCE = "強制關閉"


@contextmanager
def _shown_window(
    qapp: QApplication,
    ctrl: Controller,
    timeout_ms: int,
    *,
    search_runner: BackgroundRunner | None = None,
) -> Generator[tuple[MainWindow, BackgroundRunner]]:
    runner = BackgroundRunner()
    window = MainWindow(
        ctrl,
        interactive_runner=runner,
        search_runner=search_runner,
        close_timeout_ms=timeout_ms,
    )
    window.statusBar()  # Lay out the status bar before sampling its first message.
    window.show()
    qapp.processEvents()
    try:
        yield window, runner
    finally:
        assert runner.quiesce()
        if search_runner is not None:
            assert search_runner.quiesce()
        driver = ComponentDriver(window)
        if any(dialog.title == _TIMEOUT for dialog in driver.dialogs()):
            driver.dialog(_TIMEOUT).click(_RETRY)
        for dialog in window.findChildren(QDialog):
            if dialog.isVisible():
                dialog.reject()
        close_discarding_changes(window)
        window.deleteLater()
        qapp.processEvents()


def _submit_blocker(runner: BackgroundRunner, release: Event) -> None:
    runner.submit(
        release.wait, on_done=lambda _: None, on_error=lambda exc: pytest.fail(str(exc))
    )


@pytest.fixture
def close_host(
    qapp: QApplication,
    request: pytest.FixtureRequest,
    twotone_controller: Controller,
    tmp_path: Path,
) -> Iterator[tuple[MainWindow, BackgroundRunner, Event]]:
    twotone_controller.save_session(str(tmp_path / "before-close.h5"))
    # The queued callback releases the worker; this deadline only guards hangs.
    with _shown_window(qapp, twotone_controller, getattr(request, "param", 30_000)) as (
        window,
        runner,
    ):
        release = Event()
        _submit_blocker(runner, release)
        try:
            yield window, runner, release
        finally:
            release.set()


def test_close_waits_with_editing_disabled_and_ignores_another_close(
    close_host,
) -> None:
    window, _, release = close_host
    driver = ComponentDriver(window)
    waiting = []

    def finish_work_during_wait() -> None:
        # Send the second Qt close event even while QWidget.close is in flight.
        repeat = QCloseEvent()
        QCoreApplication.sendEvent(window, repeat)
        waiting.append(
            (
                driver.status(),
                driver.observe(object_name="fluxdep.spectrum.add"),
                repeat.isAccepted(),
            )
        )
        release.set()

    QTimer.singleShot(0, finish_work_during_wait)
    driver.close_window()

    assert waiting[0][0].text == _WAITING
    assert waiting[0][1].visible and not waiting[0][1].enabled
    assert waiting[0][2] is False
    qt_until(lambda: not window.isVisible(), label="window closes after drain")
    assert not driver.dialogs()


@pytest.mark.parametrize("close_host", [0], indirect=True)
def test_close_timeout_retains_plot_and_retry_waits_again(
    close_host, tmp_path: Path
) -> None:
    window, runner, release = close_host
    driver = ComponentDriver(window)
    plot = driver.plots()
    evidence = Path(os.environ.get("FLUXDEP_CLOSE_EVIDENCE", str(tmp_path)))
    driver.screenshot(evidence / "01-before-close.png")

    driver.close_window()

    assert [dialog.title for dialog in driver.dialogs()] == [_TIMEOUT]
    assert driver.status().text == _WAITING
    assert driver.plots() == plot
    driver.screenshot(evidence / "02-timeout.png")
    assert not window.close()
    assert [dialog.title for dialog in driver.dialogs()] == [_TIMEOUT]

    driver.dialog(_TIMEOUT).click(_RETRY)
    assert [dialog.title for dialog in driver.dialogs()] == [_TIMEOUT]
    driver.screenshot(evidence / "03-second-timeout.png")

    release.set()
    qt_until(lambda: runner.quiesce(timeout_ms=0), label="worker and delivery drain")
    assert [dialog.title for dialog in driver.dialogs()] == [_TIMEOUT]
    driver.dialog(_TIMEOUT).click(_RETRY)
    assert not window.isVisible()


@pytest.mark.parametrize("close_host", [0], indirect=True)
def test_force_closes_the_window_without_waiting_for_the_worker(close_host) -> None:
    window, runner, release = close_host
    driver = ComponentDriver(window)
    driver.close_window()

    assert [dialog.title for dialog in driver.dialogs()] == [_TIMEOUT]
    driver.dialog(_TIMEOUT).click(_FORCE)

    assert not window.isVisible()
    assert not release.is_set() and not runner.quiesce(timeout_ms=0)


@pytest.mark.parametrize("close_host", [0], indirect=True)
def test_close_retires_an_open_editor_before_waiting(close_host) -> None:
    window, _, _ = close_host
    driver = ComponentDriver(window)
    driver.click(object_name="fluxdep.spectrum.add")
    assert [dialog.title for dialog in driver.dialogs()] == ["Load spectrum"]

    # A platform close event can reach the window even if a modal owns input.
    window.close()

    assert [dialog.title for dialog in driver.dialogs()] == [_TIMEOUT]
    driver.dialog(_TIMEOUT).click(_FORCE)
    assert not window.isVisible()


def test_close_stops_pending_twotone_preview_and_discards_late_points(
    qapp: QApplication,
    twotone_controller: Controller,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    clock = Clock()
    # Replace the external timer so expiry is driven by the test, not 80 ms of wall time.
    monkeypatch.setattr(QtCore, "QTimer", clock.timer)
    queue = InteractiveQueue()
    ctrl = Controller(twotone_controller.state, interactive_background=queue.submit)
    with _shown_window(qapp, ctrl, 0) as (window, runner):
        driver = ComponentDriver(window)
        release = Event()
        _submit_blocker(runner, release)
        try:
            driver.click(object_name="fluxdep.stage.sample")
            publication = queue.jobs.pop()
            driver.close_window()
            prompt = driver.dialog("Unsaved changes")
            assert not prompt.observe("Save").enabled
            evidence = Path(os.environ.get("FLUXDEP_CLOSE_EVIDENCE", str(tmp_path)))
            prompt.screenshot(evidence / "pending-sample-unsaved.png")
            prompt.click("Cancel")
            assert driver.observe(object_name="fluxdep.stage.sample").visible
            assert (
                "computing" in driver.observe(object_name="fluxdep.stage.sample").text
            )
            runner.submit(
                lambda: None,
                on_done=lambda _: None,
                on_error=lambda exc: pytest.fail(str(exc)),
            )
            driver.close_window()
            driver.dialog("Unsaved changes").click("Don't save")
            assert [dialog.title for dialog in driver.dialogs()] == [_TIMEOUT]
            clock.advance(80)
            assert not queue.jobs, "the pending preview must not submit during close"

            driver.dialog(_TIMEOUT).click(_FORCE)
            assert not window.isVisible()
            before = ctrl.state.get_spectrum("two").point_count
            publication.complete()
            assert ctrl.state.get_spectrum("two").point_count == before == 0
        finally:
            release.set()


def test_filter_preview_counts_as_app_work_and_is_abandoned_on_force(
    qapp: QApplication, cross_controller: Controller, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = Event(), Event()
    project = selector.project_cross_selection

    def gated_project(
        inputs: CrossSelectionInputs, state: CrossSelectionState, *, previous=None
    ):
        started.set()
        release.wait()
        return project(inputs, state, previous=previous)

    # Gate the pure computation to prove the app runner cannot report idle while it runs.
    monkeypatch.setattr(selector, "project_cross_selection", gated_project)
    with _shown_window(qapp, cross_controller, 0) as (window, runner):
        driver = ComponentDriver(window)
        try:
            driver.select_tab("Fit")
            qt_until(started.is_set, label="Filter preview entered")
            assert not runner.quiesce(timeout_ms=0)

            driver.close_window()
            driver.dialog("Unsaved changes").click("Don't save")
            assert [dialog.title for dialog in driver.dialogs()] == [_TIMEOUT]
            assert driver.plots().axes
            driver.dialog(_TIMEOUT).click(_FORCE)
            assert not window.isVisible() and not release.is_set()
        finally:
            release.set()


def test_close_cancels_search_and_force_discards_its_late_success(
    qapp: QApplication,
    cross_controller: Controller,
    search_database_hdf5: str,
) -> None:
    started, release, cancellation_observed = Event(), Event(), Event()

    class LateSuccessRunner(BackgroundRunner):
        def submit(
            self,
            work: Callable[[], object],
            *,
            on_done: Callable[[object], None],
            on_error: Callable[[BackgroundError], None],
            run_in_pool: bool = True,
            enter: AbstractContextManager[object] | None = None,
        ) -> None:
            def late_delivery() -> object:
                started.set()
                release.wait()
                try:
                    return work()
                except SearchCancelled:
                    cancellation_observed.set()
                    # Simulate a completion that raced with cancellation at delivery.
                    return completed_result

            super().submit(
                late_delivery,
                on_done=on_done,
                on_error=on_error,
                run_in_pool=run_in_pool,
                enter=enter,
            )

    search_runner = LateSuccessRunner()
    ctrl = Controller(
        cross_controller.state,
        interactive_owner=QtOwnerScheduler(),
        search_runtime=FluxDepSearchRuntime(
            search_runner, ProgressService(QtProgressTransport())
        ),
    )
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    ctrl.set_fit_params(
        search_database_hdf5,
        ParamBounds(EJ=(2, 15), EC=(0.2, 2), EL=(0.1, 2)),
        TransitionDict({"transitions": [(0, 1)]}),
        None,
        None,
    )
    inputs = ctrl.capture_search()
    completed_result = perfect_fit_result(inputs.fluxs, inputs.freqs, inputs.bounds)
    with _shown_window(qapp, ctrl, 0, search_runner=search_runner) as (window, _):
        driver = ComponentDriver(window)
        try:
            token = ctrl.search.start()
            qt_until(started.is_set, label="search worker entered")
            driver.close_window()
            driver.dialog("Unsaved changes").click("Don't save")
            assert [dialog.title for dialog in driver.dialogs()] == [_TIMEOUT]
            driver.dialog(_TIMEOUT).click(_FORCE)
            assert not window.isVisible()

            release.set()
            # The released worker imports Numba before reaching its cancel check.
            assert search_runner.quiesce(timeout_ms=30_000)
            assert cancellation_observed.is_set()
            outcome = ctrl.search.outcome(token)
            assert outcome is not None and outcome.status == "cancelled"
            assert not ctrl.state.fit.has_result
        finally:
            release.set()
