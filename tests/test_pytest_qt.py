"""Exercise the test suite's Qt process contract in fresh pytest processes."""

import shutil
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.requires_subprocess

_REPO = Path(__file__).resolve().parents[1]


def test_nested_gui_session_preserves_application_and_wrapper_monitor(
    pytester: pytest.Pytester,
) -> None:
    """A nested pytest session must leave Qt usable by later tests."""
    gui = pytester.path / "gui"
    gui.mkdir()
    shutil.copyfile(_REPO / "tests/gui/conftest.py", gui / "conftest.py")
    pytester.makepyfile(app_seen="application = None")
    (gui / "test_first_gui.py").write_text(
        """
import weakref

import app_seen
from PyQt6.QtWidgets import QWidget


def test_gui(qapp):
    app_seen.application = weakref.ref(qapp)
    widget = QWidget()
    assert not widget.isVisible()
""",
        encoding="utf-8",
    )
    pytester.makepyfile(
        test_after_gui="""
import app_seen
import pytest
from PyQt6 import sip
from PyQt6.QtWidgets import QApplication, QScrollArea


def test_run_nested_gui_session(pytestconfig):
    assert QApplication.instance() is None
    assert pytest.main(["-c", str(pytestconfig.inipath), "-q", "gui"]) == 0


def test_qt_survives_nested_gui_session():
    app = QApplication.instance()
    assert app is not None, "nested GUI session destroyed the QApplication"
    assert app is app_seen.application()
    parent = QScrollArea()
    viewport = parent.viewport()  # Created and owned by C++.
    assert not sip.isdeleted(viewport)
    sip.delete(parent)
    assert sip.isdeleted(viewport), "PyQt no longer invalidates C++-owned wrappers"
"""
    )
    result = pytester.runpytest_subprocess(
        "-c", str(_REPO / "pyproject.toml"), "-q", "test_after_gui.py"
    )
    result.assert_outcomes(passed=2)


def test_pytest_forces_headless_qt_before_qapp(pytester: pytest.Pytester) -> None:
    """The suite overrides desktop settings before creating the application."""
    # Start the command offscreen. Simulate desktop settings inside the fresh
    # interpreter before pytest loads plugins, without changing the outer process.
    pytester.makeconftest(
        """
import os


def pytest_configure():
    # Fail before fixture setup if desktop settings survived plugin loading.
    assert os.environ["QT_QPA_PLATFORM"] == "offscreen"
    assert os.environ["QT_QPA_PLATFORMTHEME"] == "generic"
"""
    )
    pytester.makepyfile(
        sitecustomize="""
import os

os.environ["QT_QPA_PLATFORM"] = "wayland"
os.environ["QT_QPA_PLATFORMTHEME"] = "synthetic-desktop-theme"
""",
        test_platform="""
def test_headless_platform(qapp):
    assert qapp.platformName() == "offscreen"
""",
    )
    result = pytester.runpytest_subprocess(
        "-c", str(_REPO / "pyproject.toml"), "-q", "test_platform.py"
    )
    result.assert_outcomes(passed=1)


def _run_guard_session(pytester: pytest.Pytester, source: str) -> pytest.RunResult:
    pytester.makepyfile(test_guard=source)
    return pytester.runpytest_subprocess(
        "-c", str(_REPO / "pyproject.toml"), "-v", "test_guard.py"
    )


def test_matplotlib_callback_outcome_does_not_depend_on_qapp(
    pytester: pytest.Pytester,
) -> None:
    """A draw callback must fail the test before and after another test uses qapp."""
    pytester.makepyfile(
        test_callbacks="""
import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QApplication


def draw(callback):
    canvas = FigureCanvasAgg(Figure())
    canvas.mpl_connect("draw_event", callback)
    canvas.draw()


def check_normal_callback():
    calls = []
    draw(lambda event: calls.append(event.name))
    assert calls == ["draw_event"]
    print("ordinary diagnostic from the callback test", file=sys.stderr)


def test_normal_without_app():
    assert QApplication.instance() is None
    check_normal_callback()


def test_broken_without_app():
    assert QApplication.instance() is None

    def explode_without_app(event):
        raise ValueError("synthetic draw failure without app")

    draw(explode_without_app)


def test_use_qapp(qapp):
    assert QApplication.instance() is qapp


def test_normal_after_qapp():
    assert QApplication.instance() is not None
    check_normal_callback()


def test_broken_after_qapp():
    assert QApplication.instance() is not None

    def explode_after_qapp(event):
        raise ValueError("synthetic draw failure after qapp")

    draw(explode_after_qapp)
"""
    )
    result = pytester.runpytest_subprocess(
        "-c", str(_REPO / "pyproject.toml"), "-v", "-rP", "test_callbacks.py"
    )
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.assert_outcomes(passed=3, failed=2)
    result.stdout.fnmatch_lines(
        [
            "*test_callbacks.py::test_normal_without_app PASSED*",
            "*test_callbacks.py::test_broken_without_app FAILED*",
            "*test_callbacks.py::test_use_qapp PASSED*",
            "*test_callbacks.py::test_normal_after_qapp PASSED*",
            "*test_callbacks.py::test_broken_after_qapp FAILED*",
        ]
    )
    result.stdout.fnmatch_lines(
        [
            "*def explode_without_app(event):*",
            "*ValueError: synthetic draw failure without app*",
            "*def explode_after_qapp(event):*",
            "*ValueError: synthetic draw failure after qapp*",
        ]
    )


def test_matplotlib_callback_policy_lasts_until_outer_pytest_returns(
    pytester: pytest.Pytester,
) -> None:
    """Run pytest.main in a fresh process so we can observe outer-session cleanup."""
    pytester.makepyfile(
        callback_example="""
import pytest


def process_failure(registry):
    calls = []

    def fail():
        calls.append("event")
        raise ValueError("synthetic registry failure")

    registry.connect("event", fail)
    registry.process("event")
    assert calls == ["event"]


def expect_callback_failure(registry):
    with pytest.raises(ValueError, match="synthetic registry failure"):
        process_failure(registry)
""",
        test_inner="""
from matplotlib.cbook import CallbackRegistry

from callback_example import expect_callback_failure


def test_nested_session(qapp):
    expect_callback_failure(CallbackRegistry())
""",
        test_outer="""
import pytest
from matplotlib.cbook import CallbackRegistry

from callback_example import expect_callback_failure, process_failure


collection_registry = CallbackRegistry()


def test_explicit_handler(qapp):
    errors = []
    process_failure(CallbackRegistry(errors.append))
    process_failure(CallbackRegistry(exception_handler=errors.append))
    assert [str(error) for error in errors] == ["synthetic registry failure"] * 2


def test_outer_session(qapp, pytestconfig):
    expect_callback_failure(collection_registry)
    assert pytest.main(["-c", str(pytestconfig.inipath), "-q", "test_inner.py"]) == 0
    expect_callback_failure(CallbackRegistry())
""",
    )
    runner = pytester.makepyfile(
        f"""
import pytest
from matplotlib.cbook import CallbackRegistry
from PyQt6.QtWidgets import QApplication

from callback_example import process_failure


assert pytest.main(["-c", {str(_REPO / "pyproject.toml")!r}, "-q", "test_outer.py"]) == 0
assert QApplication.instance() is not None
process_failure(CallbackRegistry())
"""
    )

    result = pytester.runpython(runner)
    assert result.ret == pytest.ExitCode.OK
    result.assert_outcomes(passed=2)


@pytest.mark.parametrize("replace", [False, True], ids=["destroyed", "replaced"])
def test_qapplication_identity_violation_fails_at_teardown(
    pytester: pytest.Pytester, replace: bool
) -> None:
    violation = "replaced" if replace else "destroyed"
    result = _run_guard_session(
        pytester,
        f"""
import pytest
from PyQt6 import sip
from PyQt6.QtWidgets import QApplication


@pytest.fixture
def application(qapp):
    yield qapp
    sip.delete(qapp)
    if {replace!r}:
        global replacement
        replacement = QApplication([])
        assert QApplication.instance() is replacement
    else:
        assert QApplication.instance() is None


def test_change_application(application):
    assert QApplication.instance() is application
""",
    )

    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(
        [
            "*ERROR at teardown of test_change_application*",
            f"*QApplication was {violation}*PyQt wrapper monitor*permanently disabled*"
            "SIGSEGV*Use qapp*application lifecycle tests in a subprocess*",
        ]
    )


def test_app_created_without_qapp_survives_fixture_teardown(
    pytester: pytest.Pytester,
) -> None:
    result = _run_guard_session(
        pytester,
        """
import gc
import weakref

import pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture
def application():
    return QApplication([])


def test_create_application(application):
    global original
    original = weakref.ref(application)
    assert QApplication.instance() is application


def test_application_stays_alive():
    gc.collect()
    assert original() is not None, "application created outside qapp was destroyed"
    assert QApplication.instance() is original()
""",
    )

    result.assert_outcomes(passed=2)


@pytest.mark.parametrize(
    ("app_type", "leave_gui_app"),
    [
        ("QApplication", False),
        ("QCoreApplication", False),
        ("QCoreApplication", True),
    ],
    ids=["first-gui-test", "core-app-destroyed", "monitor-disabled-with-gui-app"],
)
def test_disabled_wrapper_monitor_fails_the_only_qt_test(
    pytester: pytest.Pytester, app_type: str, leave_gui_app: bool
) -> None:
    result = _run_guard_session(
        pytester,
        f"""
from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import QApplication


def test_disable_monitor():
    app = {app_type}([])
    sip.delete(app)
    assert QCoreApplication.instance() is None
    if {leave_gui_app!r}:
        global replacement
        replacement = QApplication([])
""",
    )

    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(
        [
            "*ERROR at teardown of test_disable_monitor*",
            "*PyQt wrapper monitor no longer invalidates C++-owned wrappers*"
            "permanently disabled*SIGSEGV*Use qapp*application lifecycle tests in a subprocess*",
        ]
    )


def test_probe_exception_is_reported_as_teardown_failure(
    pytester: pytest.Pytester,
) -> None:
    result = _run_guard_session(
        pytester,
        """
from PyQt6.QtCore import QStringListModel


def test_break_probe():
    # Inject a Qt probe failure without depending on the guard's private functions.
    def broken_mime_data(self, indexes):
        raise ValueError("synthetic Qt probe failure")

    # Leave the fault active through report generation in this subprocess only.
    QStringListModel.mimeData = broken_mime_data


def test_unrelated():
    pass


def test_requests_qapp(qapp):
    pass
""",
    )

    result.assert_outcomes(passed=2, errors=2)
    result.stdout.fnmatch_lines(
        [
            "*test_guard.py::test_unrelated PASSED*",
            "*ERROR at teardown of test_break_probe*",
            "*Cannot check Qt process invariants: ValueError: synthetic Qt probe failure*",
            "*ERROR at setup of test_requests_qapp*",
            "*test_guard.py::test_break_probe*synthetic Qt probe failure*",
        ]
    )


def test_bare_qcoreapplication_fails_at_teardown(pytester: pytest.Pytester) -> None:
    result = _run_guard_session(
        pytester,
        """
from PyQt6.QtCore import QCoreApplication


def test_leave_bare_app():
    global app
    app = QCoreApplication([])
    assert QCoreApplication.instance() is app
""",
    )

    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(
        [
            "*ERROR at teardown of test_leave_bare_app*",
            "*bare QCoreApplication*Use qapp*application lifecycle tests in a subprocess*",
        ]
    )


def test_bare_qcoreapplication_blocks_qapp_fixture_setup(
    pytester: pytest.Pytester,
) -> None:
    result = _run_guard_session(
        pytester,
        """
import pytest
from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import QWidget


@pytest.fixture(scope="session", autouse=True)
def bare_app():
    return QCoreApplication([])


def test_build_widget(qapp):
    widget = QWidget()
    assert not widget.isVisible()
""",
    )

    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(
        [
            "*ERROR at setup of test_build_widget*",
            "*bare QCoreApplication*Use qapp*application lifecycle tests in a subprocess*",
        ]
    )


@pytest.mark.parametrize("destroy", [False, True], ids=["bare-core", "deleted-qapp"])
def test_poisoned_process_blocks_only_tests_requesting_qapp(
    pytester: pytest.Pytester, destroy: bool
) -> None:
    if destroy:
        poison = """
def test_poison_process(qapp):
    from PyQt6 import sip
    sip.delete(qapp)
"""
        violation = "QApplication was destroyed"
    else:
        poison = """
def test_poison_process():
    from PyQt6.QtCore import QCoreApplication
    global bare_app
    bare_app = QCoreApplication([])
"""
        violation = "bare QCoreApplication"

    result = _run_guard_session(
        pytester,
        """
from pathlib import Path

import pytest
"""
        + poison
        + """

@pytest.fixture(scope="session")
def qt_dependency(qapp):
    Path("qt_dependency_ran").touch()
    return qapp


def test_transitive_request(qt_dependency):
    pass


def test_no_qt_request():
    assert 2 + 2 == 4


def test_direct_request(qapp):
    pass
""",
    )

    result.assert_outcomes(passed=2, errors=3)
    result.stdout.fnmatch_lines(
        [
            "*test_guard.py::test_no_qt_request PASSED*",
            "*ERROR at teardown of test_poison_process*",
            "*ERROR at setup of test_transitive_request*",
            f"*test_guard.py::test_poison_process*{violation}*",
            "*ERROR at setup of test_direct_request*",
            f"*test_guard.py::test_poison_process*{violation}*",
        ]
    )
    assert not (pytester.path / "qt_dependency_ran").exists()


def test_healthy_monitor_without_app_passes_quietly(pytester: pytest.Pytester) -> None:
    result = _run_guard_session(
        pytester,
        """
from PyQt6.QtCore import QCoreApplication


def test_no_application():
    assert QCoreApplication.instance() is None
""",
    )

    result.assert_outcomes(passed=1)
    assert "QSocketNotifier" not in result.stderr.str()


def test_guard_does_not_load_qt(pytester: pytest.Pytester) -> None:
    pytester.makeini(
        f"[pytest]\npythonpath = {_REPO}\naddopts = -p no:pytest-qt -p tests._qt_process\n"
    )
    pytester.makepyfile(
        test_no_qt="""
import sys


def test_first():
    assert "PyQt6.QtCore" not in sys.modules


def test_second():
    assert "PyQt6.QtCore" not in sys.modules
"""
    )

    result = pytester.runpytest_subprocess("-q", "test_no_qt.py")
    result.assert_outcomes(passed=2)
