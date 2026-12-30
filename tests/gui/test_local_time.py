"""Recorded UTC instants shown in the computer's own time zone."""

from datetime import UTC, datetime

from zcu_tools.gui.local_time import local_time


def test_a_recorded_instant_reads_as_local_wall_time() -> None:
    recorded = datetime(2026, 10, 9, 7).astimezone(UTC)
    assert local_time(recorded) == "2026-10-09 07:00:00"
    assert local_time(None, "Unknown time") == "Unknown time"
