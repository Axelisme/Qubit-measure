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
    pytester.makepyfile(
        sitecustomize="""
import os

os.environ["QT_QPA_PLATFORM"] = "wayland"
os.environ["QT_QPA_PLATFORMTHEME"] = "synthetic-desktop-theme"
""",
        test_platform="""
import os


def test_headless_platform(request):
    # Fail safely before requesting an application if desktop settings survived.
    assert os.environ["QT_QPA_PLATFORM"] == "offscreen"
    assert os.environ["QT_QPA_PLATFORMTHEME"] == "generic"
    qapp = request.getfixturevalue("qapp")
    assert qapp.platformName() == "offscreen"
""",
    )
    result = pytester.runpytest_subprocess(
        "-c", str(_REPO / "pyproject.toml"), "-q", "test_platform.py"
    )
    result.assert_outcomes(passed=1)
