"""A Measure app and script probe for startup-script scenarios."""

from __future__ import annotations

import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.device import FakeDevice, FakeDeviceInfo
from zcu_tools.gui.app.measure.app import MeasureGuiBehavior
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.runtime import GuiAssembly
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)

from tests._lab import synthetic_lab
from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._synthetic import SampleAdapter
from tests.program._profiles import load_soccfg


class ClosingDevice(FakeDevice):
    info_model = FakeDeviceInfo

    calls: list[str]

    def close(self) -> None:
        self.calls.append("hardware")
        super().close()


class StartupProbe(ModuleType):
    calls: list[str]
    started: threading.Event
    release: threading.Event
    worker_ids: list[int]
    driver: ClosingDevice
    soccfg: object
    tab: str
    connection_threads: list[int]


type StartupApp = tuple[
    MeasureGuiBehavior[None], GuiAssembly, Controller, MainWindow, StartupProbe
]


@contextmanager
def startup_session(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[StartupApp]:
    """Assemble a window at synthetic/first and import its probe as startup_probe."""
    registry = Registry()
    registry.register("sample", SampleAdapter)
    previous_hook = sys.excepthook
    behavior = MeasureGuiBehavior(
        synthetic_lab(registry), clean=True, project_root=str(tmp_path)
    )
    assembly = behavior.assemble(None)
    behavior.before_show(assembly)
    ctrl = assembly.controller
    window = assembly.window
    assert isinstance(ctrl, Controller) and isinstance(window, MainWindow)
    probe = StartupProbe("startup_probe")
    probe.calls = []
    probe.started = threading.Event()
    probe.release = threading.Event()
    probe.worker_ids = []
    probe.connection_threads = []
    probe.driver = ClosingDevice(fast_mode=True)
    probe.driver.calls = probe.calls
    probe.soccfg = load_soccfg()
    monkeypatch.setitem(sys.modules, "startup_probe", probe)
    ctrl.entry_control.new_entry(EntryRequest("synthetic"))
    ctrl.entry_control.new_point(PointCreateRequest("first", "", CommandOrigin("gui")))
    try:
        yield behavior, assembly, ctrl, window, probe
    finally:
        probe.release.set()
        behavior.close(assembly)
        sys.excepthook = previous_hook
        qapp.processEvents()


def write_script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "startup.py"
    path.write_text(
        "import startup_probe as p\nimport threading\n\ndef startup(ctx):\n" + body,
        encoding="utf-8",
    )
    return path


def run_script(ctrl: Controller, path: Path) -> None:
    """Run a synthetic script and surface its public assertions at the runner seam."""
    token = ctrl.start_startup(path)
    qt_until(
        lambda: ctrl.operation_control.operation_outcome(token) is not None,
        label="synthetic facet script",
    )
    outcome = ctrl.operation_control.operation_outcome(token)
    assert outcome is not None and outcome.status == "finished", outcome
