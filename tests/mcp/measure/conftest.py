"""Shared fixtures for MCP measure tests.

Every test runs without process-global MCP call-log files. Tests that drive a
real GUI seam request pytest-qt's process-wide ``qapp`` fixture.
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Never

import pytest

from tests._recipe_files import forget_modules_under
from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry

from ._recipe_writeback_support import WritebackGui
from ._support import MeasureClient


@pytest.fixture(autouse=True)
def forbid_process_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail at the OS boundary if an in-process MCP test tries to spawn a GUI."""

    def unexpected_process(*args: object, **kwargs: object) -> Never:
        pytest.fail(f"In-process MCP test attempted subprocess.Popen: {args!r}")

    monkeypatch.setattr("subprocess.Popen", unexpected_process)


@pytest.fixture(autouse=True)
def disable_call_log(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZCU_MCP_CALL_LOG", "0")


@pytest.fixture(autouse=True)
def forget_test_recipes(tmp_path: Path) -> Iterator[None]:
    """Drop recipe and lab modules a test loaded from tmp_path, after its own teardown."""
    yield
    forget_modules_under(tmp_path)


@pytest.fixture
def clients(tmp_path: Path) -> Iterator[list[MeasureClient]]:
    created: list[MeasureClient] = []
    yield created
    for client in created:
        client.context.session.close()


@pytest.fixture
def writeback_registry() -> Iterator[None]:
    before = registry_state()
    try:
        register_fakes()
        installed = registry_state()
        yield
        assert registry_state() == installed
    finally:
        restore_registry(before)


@pytest.fixture
def writeback_gui(
    tmp_path: Path,
    writeback_registry: None,
) -> Iterator[Callable[[bool, bool], WritebackGui]]:
    owners: list[WritebackGui] = []

    def create(module: bool, partial: bool) -> WritebackGui:
        gui = WritebackGui(tmp_path, module=module, partial=partial)
        owners.append(gui)
        return gui

    try:
        yield create
    finally:
        for gui in owners:
            gui.owner.shutdown()
