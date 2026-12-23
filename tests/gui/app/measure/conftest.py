"""Shared fixtures for Measure windows and artifact owners."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from qtpy.QtWidgets import QApplication

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.ui.main_window import MainWindow

    from tests.gui.app.measure._native_save_support import NativeSaveSession
    from tests.gui.app.measure._startup_support import StartupApp


@pytest.fixture
def native_session(tmp_path: Path, qapp: QApplication) -> Generator[NativeSaveSession]:
    from tests.gui.app.measure._native_save_support import native_save_session

    with native_save_session(tmp_path, qapp) as session:
        yield session


@pytest.fixture
def startup_app(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[StartupApp]:
    from tests.gui.app.measure._startup_support import startup_session

    with startup_session(qapp, tmp_path, monkeypatch) as session:
        yield session


@pytest.fixture
def named_dialog_host(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[MainWindow, int]]:
    """Start a real Measure window and loopback owner without hardware or solvers."""
    from qtpy.QtCore import QCoreApplication, QEvent
    from zcu_tools.gui.app.measure.controller import Controller
    from zcu_tools.gui.app.measure.registry import Registry
    from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
    from zcu_tools.gui.app.measure.state import State
    from zcu_tools.gui.app.measure.ui.main_window import MainWindow
    from zcu_tools.gui.event_bus import BaseEventBus
    from zcu_tools.gui.session.types import SessionEnv

    from tests.gui.session.ui._predictor_support import SyntheticCurves

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path / "cache"))
    # Controller composes the PredictorService internally without a solver injection seam.
    monkeypatch.setattr(
        Controller, "predictor_control", property(lambda _: SyntheticCurves())
    )
    controller = Controller(
        State(SessionEnv(parameters=None, soc=None, soccfg=None)),
        Registry(),
        None,
        BaseEventBus(),
        project_root=str(tmp_path),
    )
    window = MainWindow(controller, templates=lambda: {})
    controller.add_view(window)
    remote = RemoteControlAdapter(
        controller,
        ControlOptions(port=0),
        controller.owner_scheduler,
        render_view=window,
    )
    window.show()
    try:
        yield window, remote.start()
    finally:
        remote.stop()
        controller.close()
        window.dispose()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        qapp.processEvents()
