"""Force headless Qt before conftest loading and enforce one app per process.

Keep a strong reference to the observed QApplication until the process exits.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Generator
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QApplication

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_QPA_PLATFORMTHEME"] = "generic"

_application: QApplication | None = None
_poisoned_by: str | None = None


def _check_application(*, teardown: bool) -> str | None:
    """Adopt a live QApplication; check identity and the monitor at teardown."""
    global _application
    if "PyQt6.QtCore" not in sys.modules:
        return None

    from PyQt6.QtCore import QCoreApplication

    app = QCoreApplication.instance()
    if app is not None:
        from PyQt6.QtWidgets import QApplication

        if not isinstance(app, QApplication):
            return f"A bare QCoreApplication ({type(app).__name__}) remains"
        if _application is None:
            _application = app
    if not teardown:
        return None

    if _application is not None and app is not _application:
        if app is None:
            return "QApplication was destroyed"
        return "QApplication was replaced"
    return _check_wrapper_monitor(has_application=app is not None)


def _check_wrapper_monitor(*, has_application: bool) -> str | None:
    """Verify deletion invalidates the wrapper of a child created by Qt C++."""
    from PyQt6 import sip

    if has_application:
        from PyQt6.QtWidgets import QScrollArea

        area = QScrollArea()
        viewport = area.viewport()
        sip.delete(area)
        if viewport is None:
            return "Cannot check the PyQt wrapper monitor: QScrollArea has no viewport"
        invalidated = sip.isdeleted(viewport)
    else:
        from PyQt6.QtCore import QStringListModel

        # Qt creates the MIME data in C++. Parenting it to the model gives Qt
        # ownership without needing an application or an event dispatcher.
        model = QStringListModel(["monitor probe"])
        data = model.mimeData([model.index(0)])
        if data is None:
            return "Cannot check the PyQt wrapper monitor: model returned no MIME data"
        data.setParent(model)
        sip.delete(model)
        invalidated = sip.isdeleted(data)
    if not invalidated:
        return "PyQt wrapper monitor no longer invalidates C++-owned wrappers"
    return None


def _violation_message(violation: str) -> str:
    return (
        f"Qt process guard: {violation}. "
        "The PyQt wrapper monitor is permanently disabled when an application "
        "is destroyed; stale QObject wrappers can cause SIGSEGV. "
        "Use qapp and run application lifecycle tests in a subprocess."
    )


def _fail_report(report: pytest.TestReport, message: str) -> None:
    report.sections.append(("Qt process guard", message))
    report.longrepr = f"{report.longrepr}\n{message}" if report.failed else message
    report.outcome = "failed"


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Fail setup before fixtures run when the item declares a qapp dependency."""
    if (
        _poisoned_by is not None
        and isinstance(item, pytest.Function)
        and "qapp" in item.fixturenames
    ):
        pytest.fail(
            f"Cannot use qapp after a Qt process violation: {_poisoned_by}",
            pytrace=False,
        )


@pytest.hookimpl(tryfirst=True)
def pytest_fixture_setup(fixturedef: pytest.FixtureDef[object]) -> None:
    """Fail qapp setup before pytest-qt can return a non-widget application."""
    if fixturedef.argname == "qapp":
        violation = _check_application(teardown=False)
        if violation is not None:
            pytest.fail(_violation_message(violation), pytrace=False)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Keep any observed QApplication alive until process exit.

    Record the first violation on the item's teardown report.
    """
    global _poisoned_by
    report = yield
    if _poisoned_by is not None:
        return report

    # Observe the app before user code or fixture cleanup can release it.
    teardown = call.when == "teardown"
    if not teardown and _application is not None:
        return report
    try:
        violation = _check_application(teardown=teardown)
    except Exception as exc:
        # Report ordinary probe errors without swallowing interrupts or pytest outcomes.
        logging.getLogger(__name__).exception("Qt process probe failed")
        violation = f"Cannot check Qt process invariants: {type(exc).__name__}: {exc}"
    if teardown and violation:
        _poisoned_by = f"{item.nodeid}: {violation}"
        _fail_report(report, _violation_message(_poisoned_by))
    return report
