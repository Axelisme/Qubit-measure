"""Shared fixtures for MCP measure tests.

Every test runs without process-global MCP call-log files. Tests that drive a
real GUI seam request pytest-qt's process-wide ``qapp`` fixture.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Never

import pytest

from tests._recipe_files import forget_modules_under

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
