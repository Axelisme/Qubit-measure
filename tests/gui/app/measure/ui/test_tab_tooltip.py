"""The tab tooltip identifies the data the tab holds; Analysis shows its summary."""

from __future__ import annotations

import re
import shutil
from collections.abc import Iterator
from threading import Event
from typing import Any

import pytest
from zcu_tools.gui.app.measure.adapter import Analysis
from zcu_tools.gui.app.measure.ui.run_load_dialog import RunLoadDialog

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._native_save_support import PaneSummary
from tests.gui.app.measure._offline_app import (
    EXPERIMENT,
    experiment,
    offline_app,
    press,
    wait_enabled,
)
from tests.gui.app.measure.ui._qt_interactions import modal_action


@pytest.fixture
def gate() -> Iterator[Event]:
    """Hold the Run until set, and never past the test."""
    event = Event()
    yield event
    event.set()


def test_the_tooltip_follows_the_run_and_the_loaded_file(
    qapp, tmp_path, gate: Event
) -> None:
    def wait(plots: object) -> None:
        assert gate.wait(timeout=10)

    with offline_app(qapp, tmp_path, experiment(run_figures=wait)) as (_, flow, _):
        assert flow.hover_tab(EXPERIMENT) == EXPERIMENT
        flow.click("Run")
        running = f"{EXPERIMENT} — Run in progress"
        assert flow.hover_tab(f"● {EXPERIMENT}") == running
        gate.set()
        wait_enabled(flow, "Run")
        first = flow.hover_tab(EXPERIMENT).splitlines()
        assert first[:-1] == [
            EXPERIMENT,
            "Source: This Run",
            "Entry: offline",
            "Point: p",
        ]
        assert re.fullmatch(r"Run ID: \d{8}T\d{6}Z-[a-z0-9]{6}", first[-1])

        flow.select_tab("Data")
        flow.click("Save All")
        [saved] = tmp_path.rglob("*.h5")
        copy = shutil.copy(saved, tmp_path / "scan  A &amp; 'run'.h5")
        flow.select_tab("Run")
        press(flow, "Run")
        assert flow.hover_tab(EXPERIMENT).splitlines()[-1] != first[-1]

        def choose(dialog: RunLoadDialog) -> None:
            ComponentDriver(dialog).choose_file(
                "File…", copy, chooser_title="Load native data file"
            )

        flow.select_tab("Data")
        modal_action(qapp, lambda: flow.click("Load Data"), [(RunLoadDialog, choose)])
        assert flow.hover_tab(EXPERIMENT).splitlines() == [
            EXPERIMENT,
            f"Source: Loaded file — {copy.name}",
            *first[2:],
        ]

        gate.clear()
        flow.select_tab("Run")
        flow.click("Run")
        assert flow.hover_tab(f"● {EXPERIMENT}") == running
        gate.set()
        wait_enabled(flow, "Run")


def test_an_open_tooltip_changes_with_the_data(qapp, tmp_path) -> None:
    """A Load by RPC, as an agent does it, while the pointer rests on the tab."""
    with offline_app(qapp, tmp_path, experiment()) as (app, flow, tab_id):
        press(flow, "Run")
        flow.select_tab("Data")
        flow.click("Save All")
        [saved] = tmp_path.rglob("*.h5")
        params = {"tab_id": tab_id, "data_path": str(saved)}
        app.invoke("connect", {"port": app.remote.port, "mode": "owner"})
        assert "This Run" in flow.hover_tab(EXPERIMENT)
        app.invoke("rpc_call", {"method": "tab.load_data", "params": params})
        assert "This Run" not in (flow.visible_tooltip() or "")
        assert saved.name in flow.hover_tab(EXPERIMENT)


def test_the_analysis_page_shows_the_summary_the_agent_reads(qapp, tmp_path) -> None:
    lines = ["Source gain: 1", "Applied setting: 0 MHz"]

    def analyze(req: Any, *, plots: Any) -> PaneSummary:
        return PaneSummary()

    adapter = experiment(
        analysis=Analysis(
            fn=analyze, summary_lines=lambda source: tuple(lines), writeback=None
        )
    )
    with offline_app(qapp, tmp_path, adapter) as (app, flow, tab_id):
        press(flow, "Run")
        flow.select_tab("Analysis")
        shown = "analysis.summary_lines"
        assert not flow.observe(object_name=shown).visible
        press(flow, "Analyze")
        assert flow.observe(object_name=shown).text.splitlines() == lines
        pane = app.controller.tab_control.get_tab_snapshot(tab_id).analysis
        assert pane is not None
        params = {"tab_id": tab_id, "operation_id": pane.source_operation_id}
        read = {"method": "tab.get_analyze_result", "params": params}
        reply = app.invoke("rpc_call", read)
        assert reply["presentation"]["summary_lines"] == lines
        flow.select_tab("Run")
        press(flow, "Run")
        flow.select_tab("Analysis")
        assert not flow.observe(object_name=shown).visible
