"""Exercise Matplotlib callback policy and worker startup in fresh pytest processes."""

from pathlib import Path

import pytest

from tests._pytest_checkout import install_pytest_checkout

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.requires_subprocess

_REPO = Path(__file__).resolve().parents[1]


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
    pytester.makeconftest(
        """
import pytest
from matplotlib.cbook import CallbackRegistry


registry = CallbackRegistry()


@pytest.fixture
def registry_from_conftest():
    return registry
"""
    )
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


def test_explicit_handler(qapp):
    errors = []
    process_failure(CallbackRegistry(errors.append))
    process_failure(CallbackRegistry(exception_handler=errors.append))
    assert [str(error) for error in errors] == ["synthetic registry failure"] * 2


def test_outer_session(qapp, pytestconfig, registry_from_conftest):
    expect_callback_failure(registry_from_conftest)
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


def test_xdist_worker_sets_blas_defaults_before_importing_numpy(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real worker must set defaults before NumPy can initialize its pools."""
    checkout = install_pytest_checkout(pytester.path, monkeypatch)
    thread_vars = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    for name in (*thread_vars, "PYTEST_XDIST_WORKER"):
        # Do not let the outer runner supply the worker's defaults or identity.
        monkeypatch.delenv(name, raising=False)

    # sitecustomize runs in the fresh interpreter, before pytest plugins can
    # import NumPy. The finder only observes; normal finders still load NumPy.
    pytester.makepyfile(
        sitecustomize=f"""
import os
import sys


numpy_import_thread_limits = []


class NumPyImportObserver:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numpy" and not numpy_import_thread_limits:
            numpy_import_thread_limits.append(
                tuple(os.environ.get(name) for name in {thread_vars!r})
            )
        return None


sys.meta_path.insert(0, NumPyImportObserver())
"""
    )
    (checkout / "test_worker_startup.py").write_text(
        """
import importlib

from sitecustomize import numpy_import_thread_limits


def test_numpy_import_in_worker(worker_id):
    assert worker_id != "master"
    importlib.import_module("numpy")
    assert numpy_import_thread_limits == [("1", "1", "1")]
""",
        encoding="utf-8",
    )

    result = pytester.runpytest_subprocess(
        "-q", "-n", "1", "tests/test_worker_startup.py"
    )
    assert result.ret == pytest.ExitCode.OK
    result.assert_outcomes(passed=1)
