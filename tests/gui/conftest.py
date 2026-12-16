"""Shared pytest fixtures for GUI tests."""

from __future__ import annotations

import gc
from collections.abc import Generator, Iterator

import pytest
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtGui import QColor, QPalette
from qtpy.QtWidgets import QApplication


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Report visible windows only after pytest has torn down all fixtures."""
    report = yield
    if call.when == "teardown" and isinstance(QApplication.instance(), QApplication):
        windows = [
            f"{type(window).__name__}(objectName={window.objectName()!r}, "
            f"title={window.windowTitle()!r})"
            for window in QApplication.topLevelWidgets()
            if window.isVisible()
        ]
        if windows:
            message = f"Visible top-level windows after {item.nodeid}: " + "; ".join(
                sorted(windows)
            )
            report.sections.append(("Visible top-level windows", message))
            # Preserve any fixture teardown error as well as the window evidence.
            report.longrepr = (
                f"{report.longrepr}\n{message}" if report.failed else message
            )
            report.outcome = "failed"
    return report


@pytest.fixture(scope="module", autouse=True)
def plotting_state_policy(request: pytest.FixtureRequest) -> Iterator[None]:
    """Identify modules that leak shutdown state or live figure attachments."""
    from zcu_tools.gui.plotting import dump_plot_state, is_shutting_down

    # GC and DeferredDelete only remove attachments, so equal snapshots need no collection.
    before = (is_shutting_down(), dump_plot_state().attached_figures)
    if before != (False, ()):
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        gc.collect()
        before = (is_shutting_down(), dump_plot_state().attached_figures)
    yield
    after = (is_shutting_down(), dump_plot_state().attached_figures)
    if after != before:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        gc.collect()
        after = (is_shutting_down(), dump_plot_state().attached_figures)
    assert after == before, (
        f"plotting state polluter: {request.node.path}; "
        f"before={before!r}; after={after!r}"
    )


@pytest.fixture(params=["white", "#202020"], ids=["light", "dark"])
def window_palette(qapp, request):
    """A synthetic Window palette without changing application-wide colours."""
    palette = QPalette(qapp.palette())
    palette.setColor(QPalette.ColorRole.Window, QColor(request.param))
    return palette


@pytest.fixture(autouse=True, name="_drain_qt_events")
def fixture_drain_qt_events(qapp):
    """Drain pending Qt events before and after every test.

    qapp is the shared pytest-qt QApplication. This fixture processes queued
    events; it does not join workers or guarantee terminal delivery. Fixture
    owners must drain their background work before disposal: close an owned
    Measure Controller, or quiesce an owned BackgroundRunner directly. Otherwise
    a later event pump can deliver a queued callback to a freed Qt object.
    """
    qapp.processEvents()
    qapp.processEvents()
    yield
    qapp.processEvents()
    qapp.processEvents()
