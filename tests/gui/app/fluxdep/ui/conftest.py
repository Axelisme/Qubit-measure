"""Headless Qt fixtures for fluxdep-gui UI tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True, name="_drain_qt_events")
def fixture_drain_qt_events(qapp):
    """Drain pending Qt events before and after every test (xdist segfault prevention).

    See tests/gui/conftest.py for the full rationale.
    """
    qapp.processEvents()
    qapp.processEvents()
    yield
    qapp.processEvents()
    qapp.processEvents()
