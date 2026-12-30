"""Analyze publishes the same operator summary in the window and MCP."""

import re
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event

import pytest
from pydantic import JsonValue
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication
from zcu_tools.datafile import load, save
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.metadata import RunMetadata
from zcu_tools.experiment.native_persistence import save_run
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter, Analysis
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.app.measure.ui.run_load_dialog import RunLoadDialog
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)

from tests.experiment._saving_support import SavingCfg, SavingCore, SavingResult
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._native_save_support import (
    AnalysisSavingAdapter,
    AnalysisSavingAdapter_analyze,
    NativeSaveSession,
    PaneParams,
)
from tests.gui.app.measure.remote._form_rpc import FormRpc
from tests.gui.app.measure.remote._helpers import make_view
from tests.gui.app.measure.ui._qt_interactions import modal_action
from tests.mcp.measure._support import make_client
from tests.program._profiles import load_soccfg


def _summary_lines(source: RunRecord[SavingCfg, SavingResult]) -> tuple[str, ...]:
    if source.cfg is None or source.cfg.gain == 0.0:
        return ()
    return (f"Source gain: {source.cfg.gain:g}", "Applied setting: 0 MHz")


@pytest.fixture
def finish_run() -> Event:
    """Let the driver see the active Run before the synthetic adapter returns."""
    return Event()


@pytest.fixture
def live_registry(finish_run: Event) -> Registry:
    """Reuse the native UI fixture with an authored, source-bound summary."""

    def acquire(
        cfg: SavingCfg, *, context: RunContext
    ) -> RunRecord[SavingCfg, SavingResult]:
        if not finish_run.wait(timeout=10):
            raise RuntimeError("Driver did not release the synthetic acquisition")
        return AnalysisSavingAdapter.run(cfg, context=context)

    registry = Registry()
    registry.register(
        "saving",
        Adapter(
            spec=AnalysisSavingAdapter.spec,
            make_form=AnalysisSavingAdapter.make_form,
            run=acquire,
            guide=None,
            analysis=Analysis(
                fn=AnalysisSavingAdapter_analyze,
                options=lambda source, env: PaneParams(),
                summary_lines=_summary_lines,
            ),
        ),
    )
    return registry


_WORKFLOW_RUN_ID = "abcd0123abcd0123abcd0123abcd0123-000012-3"


def _save_source(path: Path, cfg: SavingCfg, metadata: RunMetadata) -> Path:
    source = RunRecord(
        cfg,
        SavingCore().run(cfg, context=None),
        metadata=metadata.model_dump(mode="json"),
    )
    save_run(source, path, spec=SavingCore.RUN_SPEC)
    return path


def _load_in_window(
    ui: ComponentDriver, qapp: QApplication, path: Path, *, evidence: Path | None = None
) -> None:
    ui.select_tab("Data")
    assert ui.observe("Load Data").enabled
    modal_action(
        qapp,
        lambda: ui.click("Load Data"),
        [
            (
                RunLoadDialog,
                lambda dialog: ComponentDriver(dialog).choose_file(
                    "File…",
                    path,
                    chooser_title="Load native data file",
                    evidence=evidence,
                ),
            )
        ],
    )
    assert ui.status().text == f"Loaded data from {path}"


@pytest.mark.parametrize(
    ("snapshot_override", "selection_lines"),
    [
        pytest.param(None, ("Entry: original", "Point: p"), id="recorded"),
        pytest.param({"point": 19}, (), id="unreadable"),
        pytest.param(
            {"entry_name": "original", "point": "p"},
            ("Entry: original", "Point: p"),
            id="missing-roles",
        ),
        pytest.param(
            {"entry_name": "original", "point": 19, "roles": []},
            ("Entry: original",),
            id="unreadable-point",
        ),
        pytest.param(
            {"entry_name": 19, "point": "p", "roles": []},
            ("Point: p",),
            id="unreadable-entry",
        ),
    ],
)
def test_load_tooltip_identifies_the_file_before_analysis(
    live_ui: tuple[NativeSaveSession, Controller, MainWindow, str],
    tmp_path: Path,
    qapp: QApplication,
    snapshot_override: JsonValue,
    selection_lines: tuple[str, ...],
) -> None:
    session, ctrl, window, _tab_id = live_ui
    source_path = _save_source(
        tmp_path / "scan  A &amp; 'run'.h5", SavingCfg(), session.metadata
    )
    if snapshot_override is not None:
        container = load(source_path)
        # This unused section must not prevent Load or hide recorded fields.
        container.docs["metadata"]["snapshot"] = snapshot_override
        save(source_path, container, replace=True)
    ctrl.entry_control.new_entry(EntryRequest("current"))
    ctrl.entry_control.new_point(PointCreateRequest("now", "", CommandOrigin("gui")))
    window.show()
    qapp.processEvents()
    ui = ComponentDriver(window)
    assert ui.observe(object_name="current_entry").text == "current"
    assert ui.observe(object_name="current_point").text == "now"
    _load_in_window(ui, qapp, source_path, evidence=tmp_path / "01-file-picker.png")
    ui.select_tab("Analysis")
    ui.screenshot(tmp_path / "02-loaded-before-analysis.png")
    assert ui.hover_tab(
        "saving", evidence=tmp_path / "02-loaded-tooltip.png"
    ).splitlines() == [
        "saving",
        f"Source: Loaded file — {source_path.name}",
        *selection_lines,
        "Run ID: 20261008T000000Z-a1b2c3",
    ]


@pytest.mark.parametrize("start_by_rpc", [False, True], ids=["gui", "rpc"])
def test_run_tooltip_clears_the_loaded_source_then_identifies_the_acquisition(
    live_ui: tuple[NativeSaveSession, Controller, MainWindow, str],
    finish_run: Event,
    tmp_path: Path,
    qapp: QApplication,
    start_by_rpc: bool,
) -> None:
    session, ctrl, window, tab_id = live_ui
    source_path = _save_source(tmp_path / "source.h5", SavingCfg(), session.metadata)
    soccfg = load_soccfg()
    ctrl.session_services.soc_connection.install_soc(soccfg, soccfg)
    ctrl.entry_control.open_entry(EntryRequest("original"))
    ctrl.entry_control.use_point("p")
    ctrl.add_view(window)
    window.show()
    qapp.processEvents()
    ui = ComponentDriver(window)
    _load_in_window(ui, qapp, source_path, evidence=tmp_path / "01-file-picker.png")
    assert session.metadata.run_id in ui.hover_tab(
        "saving", evidence=tmp_path / "02-previous-source-tooltip.png"
    )
    ui.select_tab("Run")
    ui.click("Refresh")
    ui.screenshot(tmp_path / "02-run-ready.png")

    try:
        if start_by_rpc:
            with _connected_rpc(ctrl) as (worker, rpc):
                previous = ui.hover_tab(
                    "saving", evidence=tmp_path / "02-before-rpc-run-tooltip.png"
                )
                assert session.metadata.run_id in previous
                started = worker.submit(
                    _rpc_result, rpc, "tab.run_start", {"tab_id": tab_id}
                )
                qt_until(started.done, label="RPC Run accepted")
                assert started.result()["operation_id"]
                assert ui.visible_tooltip(
                    evidence=tmp_path / "03-after-rpc-run-tooltip.png"
                ) in (None, "saving — Run in progress")
                ui.screenshot(tmp_path / "03-rpc-run-cleared-source.png")
                released = worker.submit(rpc.call, "control.release", {})
                qt_until(released.done)
                assert released.result()["ok"]
        else:
            ui.click("Run")
        qt_until(lambda: ui.observe("Stop").visible, label="synthetic Run active")
        assert (
            ui.hover_tab("● saving", evidence=tmp_path / "03-run-active-tooltip.png")
            == "saving — Run in progress"
        )
        ui.screenshot(tmp_path / "03-run-active.png")
    finally:
        finish_run.set()

    ui.select_tab("Analysis")
    qt_until(lambda: ui.observe("Analyze").enabled, label="Run result committed")
    tooltip = ui.hover_tab(
        "saving", evidence=tmp_path / "04-run-committed-tooltip.png"
    ).splitlines()
    assert tooltip[:-1] == ["saving", "Source: This Run", "Entry: original", "Point: p"]
    assert re.fullmatch(r"Run ID: [0-9]{8}T[0-9]{6}Z-[a-z0-9]{6}", tooltip[-1])
    assert session.metadata.run_id not in tooltip[-1]
    ui.screenshot(tmp_path / "04-run-committed.png")


def _rpc_result(
    rpc: FormRpc, method: str, params: dict[str, object]
) -> dict[str, object]:
    reply = rpc.call(method, params)
    assert reply["ok"], reply
    return reply["result"]


@contextmanager
def _connected_rpc(ctrl: Controller) -> Generator[tuple[ThreadPoolExecutor, FormRpc]]:
    remote = RemoteControlAdapter(
        ctrl, ControlOptions(port=0), QtOwnerScheduler(), render_view=make_view()
    )
    with ThreadPoolExecutor() as worker:
        connected = worker.submit(FormRpc, remote)
        qt_until(connected.done)
        rpc = connected.result()
        try:
            yield worker, rpc
        finally:
            remote.on_client_close(rpc.link, on_owner_thread=True)


def _check_mcp_summary(
    ctrl: Controller,
    tab_id: str,
    ui: ComponentDriver,
    tmp_path: Path,
    run_id: str,
    quiet_path: Path,
    original_path: Path,
) -> None:
    """Compare GUI and MCP summaries, then release control for the next UI step."""
    with _connected_rpc(ctrl) as (worker, rpc):
        client = make_client(
            tmp_path, lambda method, params: _rpc_result(rpc, method, params)
        )
        try:
            completed = worker.submit(client.call, "tab_analyze", {"tab": tab_id})
            qt_until(completed.done)
            reply = completed.result()
            assert reply.data["status"] == "finished", reply.data.get("error")
            primary = reply.data["analysis"]["primary"]
            presentation = primary["presentation"]
            assert presentation["run_id"] == run_id
            ui.screenshot(tmp_path / "03-mcp-analysis.png")
            assert primary["summary"] == {"mean": 3.0}
            assert presentation.get("summary_lines") == [
                "Source gain: 1",
                "Applied setting: 0 MHz",
            ]
            summary = "analysis.summary_lines"
            assert (
                ui.observe(object_name=summary).text.splitlines()
                == presentation["summary_lines"]
            )

            previous = ui.hover_tab(
                "saving", evidence=tmp_path / "03-before-mcp-load-tooltip.png"
            )
            assert run_id in previous
            loaded = worker.submit(
                _rpc_result,
                rpc,
                "tab.load_data",
                {"tab_id": tab_id, "data_path": str(quiet_path)},
            )
            qt_until(loaded.done)
            assert loaded.result()["data_path"] == str(quiet_path)
            assert not ui.observe(object_name=summary).visible
            assert (
                ui.visible_tooltip(evidence=tmp_path / "04-after-mcp-load-tooltip.png")
                != previous
            )
            ui.screenshot(tmp_path / "04-mcp-source-replaced.png")
            assert ui.hover_tab(
                "saving", evidence=tmp_path / "04-mcp-source-tooltip.png"
            ).splitlines() == [
                "saving",
                "Source: Loaded file — summary-free.h5",
                "Entry: original",
                "Point: Global",
                f"Run ID: {_WORKFLOW_RUN_ID}",
            ]
            analyzed = worker.submit(client.call, "tab_analyze", {"tab": tab_id})
            qt_until(analyzed.done)
            quiet = analyzed.result().data
            assert quiet["status"] == "finished", quiet.get("error")
            quiet_presentation = quiet["analysis"]["primary"]["presentation"]
            assert quiet_presentation["run_id"] == _WORKFLOW_RUN_ID
            assert "summary_lines" not in quiet_presentation
            ui.screenshot(tmp_path / "05-mcp-summary-free.png")
            assert not ui.observe(object_name=summary).visible

            assert (
                ui.hover("▾", evidence=tmp_path / "05-all-tabs-tooltip.png")
                == "All tabs"
            )
            restored = worker.submit(
                _rpc_result,
                rpc,
                "tab.load_data",
                {"tab_id": tab_id, "data_path": str(original_path)},
            )
            qt_until(restored.done)
            assert restored.result()["data_path"] == str(original_path)
            assert (
                ui.visible_tooltip(
                    evidence=tmp_path / "05-all-tabs-tooltip-after-mcp-load.png"
                )
                == "All tabs"
            )
            released = worker.submit(rpc.call, "control.release", {})
            qt_until(released.done)
            assert released.result()["ok"]
        finally:
            client.context.session.close()


def test_analysis_keeps_mcp_summary_lines_when_source_is_in_the_tooltip(
    live_ui: tuple[NativeSaveSession, Controller, MainWindow, str],
    tmp_path: Path,
    qapp: QApplication,
) -> None:
    session, ctrl, window, tab_id = live_ui
    source_path = _save_source(tmp_path / "source.h5", SavingCfg(), session.metadata)
    quiet_path = _save_source(
        tmp_path / "summary-free.h5",
        SavingCfg(gain=0.0),
        session.metadata.model_copy(update={"run_id": _WORKFLOW_RUN_ID}),
    )
    container = load(quiet_path)
    # A recorded snapshot that omits point describes Global, not a missing snapshot.
    snapshot = container.docs["metadata"]["snapshot"]
    assert isinstance(snapshot, dict)
    del snapshot["point"]
    save(quiet_path, container, replace=True)
    del container.docs["metadata"]["run_id"]
    del container.docs["metadata"]["snapshot"]
    no_id_path = tmp_path / "without-history.h5"
    save(no_id_path, container)

    ctrl.entry_control.open_entry(EntryRequest("original"))
    window.show()
    qapp.processEvents()
    ui = ComponentDriver(window)
    _load_in_window(ui, qapp, source_path, evidence=tmp_path / "01-file-picker.png")
    ui.select_tab("Analysis")
    ui.screenshot(tmp_path / "01-analysis-ready.png")
    summary = "analysis.summary_lines"
    assert not ui.observe(object_name=summary).visible
    ui.press_key(Qt.Key.Key_Space, "Analyze")
    qt_until(
        lambda: ui.observe(object_name=summary).visible,
        label="local analysis summary visible",
    )
    ui.screenshot(tmp_path / "02-local-analysis.png")
    _check_mcp_summary(
        ctrl, tab_id, ui, tmp_path, session.metadata.run_id, quiet_path, source_path
    )

    _load_in_window(ui, qapp, no_id_path, evidence=tmp_path / "06-file-picker.png")
    ui.select_tab("Analysis")
    assert ui.hover_tab(
        "saving", evidence=tmp_path / "06-without-history-tooltip.png"
    ).splitlines() == [
        "saving",
        "Source: Loaded file — without-history.h5",
    ]
    assert not ui.observe(object_name=summary).visible
    ui.screenshot(tmp_path / "06-without-history.png")
