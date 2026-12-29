from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from threading import Event

import pytest
from qtpy.QtCore import QCoreApplication, QEvent, QTimer
from qtpy.QtWidgets import QApplication, QComboBox
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import (
    ActiveSpectrumChangedPayload,
    InteractiveChangedPayload,
)
from zcu_tools.gui.app.fluxdep.state import FluxDepState
from zcu_tools.gui.app.fluxdep.ui.interactive import selector
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.ports import BackgroundError

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._window import (
    COLD_COMPILE_MS,
    SPECTRUM_CHOICE,
    close_discarding_changes,
    named,
)
from tests.gui.app.fluxdep.ui._fit_window import FitWindow
from tests.gui.app.fluxdep.ui._fit_window import fit_window as fit_window

_WAITING = "正在等待背景工作…"
_TIMEOUT = "背景工作仍在執行"
_RETRY = "再等一下"
_FORCE = "強制關閉"
_ADD = "fluxdep.spectrum.add"
_SAMPLE = "fluxdep.stage.sample"


@contextmanager
def _shutdown_window(
    qapp: QApplication,
    ctrl: Controller,
    runner: BackgroundRunner,
    *,
    close_timeout_ms: int = 0,
    on_status: Callable[[str], None] | None = None,
) -> Generator[ComponentDriver]:
    window = MainWindow(
        ctrl, interactive_runner=runner, close_timeout_ms=close_timeout_ms
    )
    if on_status is not None:
        bar = window.statusBar()
        assert bar is not None
        bar.messageChanged.connect(on_status)
    window.resize(1200, 800)
    window.show()
    driver = ComponentDriver(window)
    try:
        yield driver
    finally:
        assert runner.quiesce(timeout_ms=COLD_COMPILE_MS)
        if any(item.title == _TIMEOUT for item in driver.dialogs()):
            driver.dialog(_TIMEOUT).click(_RETRY)
        close_discarding_changes(window)
        window.deleteLater()
        qapp.processEvents()


def _timeout(driver: ComponentDriver) -> ComponentDriver:
    assert [box.title for box in driver.dialogs()] == [_TIMEOUT]
    assert not driver.observe(object_name=_ADD).enabled
    dialog = driver.dialog(_TIMEOUT)
    assert dialog.observe(_RETRY).enabled and dialog.observe(_FORCE).enabled
    return dialog


def _force(driver: ComponentDriver) -> None:
    _timeout(driver).click(_FORCE)
    assert not driver.visible().widgets and not driver.dialogs()


def test_close_freezes_editing_and_retry_waits_for_work_to_drain(
    qapp: QApplication,
    twotone_controller: Controller,
    tmp_path: Path,
) -> None:
    twotone_controller.save_session(str(tmp_path / "before-close.h5"))
    release = Event()
    runner = BackgroundRunner()
    with _shutdown_window(qapp, twotone_controller, runner) as driver:
        try:
            runner.submit(
                release.wait,
                on_done=lambda _: None,
                on_error=lambda exc: pytest.fail(str(exc)),
            )
            assert driver.observe(object_name=_ADD).enabled
            plot = driver.plots()
            driver.close_window()
            assert driver.status().text == _WAITING
            _timeout(driver).click(_RETRY)
            assert driver.plots() == plot
            _timeout(driver)
            release.set()
            qt_until(
                lambda: runner.quiesce(timeout_ms=0), label="interactive work drains"
            )
            _timeout(driver).click(_RETRY)
            assert not driver.visible().widgets and not driver.dialogs()
        finally:
            release.set()


def test_close_waits_for_work_that_finishes_within_the_limit(
    qapp: QApplication,
    twotone_controller: Controller,
    tmp_path: Path,
) -> None:
    twotone_controller.save_session(str(tmp_path / "before-close.h5"))
    release = Event()
    runner = BackgroundRunner()

    def finish_during_wait(text: str) -> None:
        # Only the owner loop that Close pumps while waiting can run this timer.
        if text == _WAITING:
            QTimer.singleShot(0, release.set)

    with _shutdown_window(
        qapp,
        twotone_controller,
        runner,
        close_timeout_ms=COLD_COMPILE_MS,
        on_status=finish_during_wait,
    ) as driver:
        try:
            runner.submit(
                release.wait,
                on_done=lambda _: None,
                on_error=lambda exc: pytest.fail(str(exc)),
            )
            driver.close_window()
            assert driver.dialogs() == ()
            assert not driver.visible().widgets
        finally:
            release.set()


def test_force_close_is_available_while_search_completion_is_pending(
    fit_window: FitWindow,
) -> None:
    fit_window.start_search()
    driver = fit_window.driver
    driver.close_window()
    prompt = driver.dialog("Unsaved changes")
    assert prompt.observe("Don't save").enabled
    prompt.click("Don't save")
    _force(driver)


def test_force_close_does_not_wait_for_twotone_worker(
    qapp: QApplication,
    twotone_controller: Controller,
) -> None:
    runner = BackgroundRunner()
    release = Event()

    def submit(
        work: Callable[[], object],
        done: Callable[[object], None],
        failed: Callable[[BackgroundError], None],
    ) -> None:
        def delayed() -> object:
            release.wait()
            return work()

        runner.submit(delayed, on_done=done, on_error=failed)

    ctrl = Controller(twotone_controller.state, interactive_background=submit)
    with _shutdown_window(qapp, ctrl, runner) as driver:
        try:
            driver.click(object_name=_SAMPLE)
            assert "computing" in driver.observe(object_name=_SAMPLE).text
            driver.close_window()
            prompt = driver.dialog("Unsaved changes")
            assert not prompt.observe("Save").enabled
            prompt.click("Cancel")
            assert "computing" in driver.observe(object_name=_SAMPLE).text
            driver.close_window()
            driver.dialog("Unsaved changes").click("Don't save")
            _force(driver)
        finally:
            release.set()


def test_force_close_does_not_wait_for_filter_background(
    qapp: QApplication,
    cross_controller: Controller,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started, release = Event(), Event()
    prepare = selector.compute_filter_backgrounds

    def delayed(spectra, kind):
        started.set()
        release.wait()
        return prepare(spectra, kind)

    # Filter's real runner accepts a delayed background computation at this seam.
    monkeypatch.setattr(selector, "compute_filter_backgrounds", delayed)
    with _shutdown_window(qapp, cross_controller, BackgroundRunner()) as driver:
        try:
            driver.select_tab("Fit")
            assert driver.tabs("Fit").current == "Fit"
            assert driver.observe(object_name="fluxdep.fit.stage.filter").checked
            qt_until(started.is_set, label="Filter worker entered")
            driver.close_window()
            driver.dialog("Unsaved changes").click("Don't save")
            _force(driver)
        finally:
            release.set()


def test_late_twotone_result_cannot_publish_to_the_closed_owner(
    qapp: QApplication,
    twotone_controller: Controller,
) -> None:
    queue = InteractiveQueue()
    ctrl = Controller(twotone_controller.state, interactive_background=queue.submit)
    window = MainWindow(ctrl)
    try:
        ctrl.interactive.begin_twotone_pick("two")
        (job,) = queue.jobs
        result = job.work()
        assert not ctrl.state.get_spectrum("two").points_completed
        window.dispose()
        job.on_done(result)
        assert not ctrl.state.get_spectrum("two").points_completed
    finally:
        window.dispose()
        window.deleteLater()
        qapp.processEvents()


def test_late_filter_background_does_not_touch_the_retired_canvas(
    qapp: QApplication,
    cross_controller: Controller,
) -> None:
    deliveries: list[Callable[[], None]] = []

    def capture(work, done, _failed):
        deliveries.append(lambda: done(work()))

    context = cross_controller.interactive.begin_cross_selection()
    view = selector.SelectorWidget(context, submit_preview=capture)
    try:
        (deliver,) = deliveries
        view.close()
        # Matplotlib exposes installed background artists without showing the widget.
        before = tuple(tuple(ax.images) for ax in view.figure.axes)
        deliver()
        assert tuple(tuple(ax.images) for ax in view.figure.axes) == before
    finally:
        view.teardown()
        view.deleteLater()
        qapp.processEvents()


def test_closed_window_ignores_the_event_still_being_dispatched(
    qapp: QApplication,
    cross_controller: Controller,
    tmp_path: Path,
) -> None:
    ctrl = cross_controller
    ctrl.save_session(str(tmp_path / "before-close.h5"))

    def retire(_payload: ActiveSpectrumChangedPayload) -> None:
        assert window.close()

    # Subscribing before the window makes this handler run first in the dispatch.
    subscription = ctrl.bus.subscribe(ActiveSpectrumChangedPayload, retire)
    window = MainWindow(ctrl)
    try:
        choice = named(window, QComboBox, SPECTRUM_CHOICE)
        before = choice.currentText()
        ctrl.set_active_spectrum("b")
        assert ctrl.state.active_spectrum == "b" and "b — TwoTone" not in before
        assert choice.currentText() == before
    finally:
        subscription.unsubscribe()
        window.dispose()
        window.deleteLater()
        qapp.processEvents()


def test_closing_during_bus_dispatch_does_not_update_the_retired_window(
    qapp: QApplication,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ctrl = Controller(FluxDepState())
    closed = False

    def retire(_payload: InteractiveChangedPayload) -> None:
        assert window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete.value)

    def observe_destruction() -> None:
        nonlocal closed
        closed = True

    # Register the earlier subscriber before constructing the hidden window.
    subscription = ctrl.bus.subscribe(InteractiveChangedPayload, retire)
    window = MainWindow(ctrl)
    window.destroyed.connect(observe_destruction)
    try:
        ctrl.bus.emit(InteractiveChangedPayload(1, "line", "a", "opened"))
        assert closed
        assert not [
            r
            for r in caplog.records
            if r.name == "zcu_tools.gui.event_bus" and r.exc_info
        ]
    finally:
        subscription.unsubscribe()
        if not closed:
            window.dispose()
            window.deleteLater()
            qapp.processEvents()
