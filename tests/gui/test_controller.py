"""Controller skeleton (tab + run flow)."""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest
from zcu_tools.datafile import save
from zcu_tools.device import FakeDevice
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.metadata import RunMetadataContent
from zcu_tools.experiment.native_persistence import (
    RestoredRun,
    metadata_from_container,
    prepare_run_data,
)
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    ContextReadiness,
    SessionEnv,
)
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.events.run import RunFinishedPayload, RunStartedPayload
from zcu_tools.gui.app.measure.events.tab import (
    TabContentChangedPayload,
    TabContentFact,
    TabInteractionChangedPayload,
    TabInteractionFact,
)
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.services import (
    create_persistence_caretaker as PersistenceCaretaker,
)
from zcu_tools.gui.app.measure.services.pane_commit import commit_run
from zcu_tools.gui.app.measure.state import DeviceStatus, RunPaneState, State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)
from zcu_tools.gui.session.device_models import (
    ConnectDeviceRequest,
    DisconnectDeviceRequest,
    SetupDeviceRequest,
)
from zcu_tools.gui.session.ports import (
    BackgroundAdmissionClosedError,
    OperationConflictError,
)
from zcu_tools.plotting.plots import Plots

from tests.gui._controller_adapter import (
    InteractiveAdapter,
    RecordingAdapter,
    RecordingCfg,
    RecordingResult,
)
from tests.gui._qt_waits import qt_until as _wait_for
from tests.gui.app.measure._load_support import historical_metadata, write_native_file
from tests.program._profiles import load_soccfg

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_ctx() -> SessionEnv:
    return SessionEnv(
        parameters=None,
        soc=MagicMock(),  # simulate connected soc
        soccfg=load_soccfg(),
    )


def _make_view() -> MagicMock:
    view = MagicMock()
    view.show_status_message = MagicMock()
    view.show_error_dialog = MagicMock()
    view.make_run_container = MagicMock(return_value=None)
    view.current_window_size.return_value = (1280, 750)
    view.current_left_panel_width.return_value = 560

    # The Controller fans diagnostics out via notify_diagnostic (ADR-0068);
    # mirror MainWindow's dispatch so tests can assert on show_*.
    def _notify(severity: str, title: str, message: str) -> None:
        if severity == "error":
            view.show_error_dialog(title or "Error", message)
        else:
            view.show_status_message(message)

    view.notify_diagnostic = MagicMock(side_effect=_notify)
    return view


class ControllerFixture:
    """Holds all objects to prevent premature GC during tests."""

    def __init__(self, cache_dir=None, *, project_root, mock_emit: bool = True) -> None:
        self.state = State(_make_ctx())
        self.registry = Registry()
        self.registry.register("fake", RecordingAdapter)
        self.registry.register("interactive", InteractiveAdapter)
        self.view = _make_view()
        from zcu_tools.gui.event_bus import BaseEventBus

        self.bus = BaseEventBus()
        if mock_emit:
            self.bus.emit = MagicMock(wraps=self.bus.emit)
        self.ctrl = Controller(
            state=self.state,
            registry=self.registry,
            view=self.view,
            bus=self.bus,
            project_root=str(project_root),
            driver_factory=lambda type_name, address: FakeDevice(
                address=address, fast_mode=True
            ),
        )
        self.ctrl.entry_control.new_entry(EntryRequest("fake_qubit"))
        self.ctrl.entry_control.new_point(
            PointCreateRequest("ctx001", "", CommandOrigin("gui"))
        )
        self.caretaker = PersistenceCaretaker(self.ctrl, cache_dir=cache_dir)
        self.ctrl.attach_caretaker(self.caretaker)


@pytest.fixture()
def cf(qapp, tmp_path) -> Iterator[ControllerFixture]:
    # Scope persistence to a temp dir so tests never read/write the real cache.
    fixture = ControllerFixture(cache_dir=tmp_path, project_root=tmp_path / "project")
    yield fixture
    # Test producers are released before teardown; close drains their queued delivery.
    fixture.ctrl.close(timeout_ms=30_000)


def _start_interactive_analysis(cf: ControllerFixture) -> tuple[str, int]:
    tab_id = cf.ctrl.tab_control.new_tab("interactive")
    commit_run(
        cf.state, tab_id, RunPaneState(result=RunRecord(cfg=None, result=object()))
    )
    token = cf.ctrl.run_analyze_control.analyze(tab_id, None)
    cf.view.mount_interactive_analysis.assert_called_once()
    assert cf.ctrl.run_analyze_control.get_interactive(tab_id) is not None
    return tab_id, token


# ---------------------------------------------------------------------------
# project_root anchoring (default result/database paths)
# ---------------------------------------------------------------------------


def test_get_project_root_returns_injected_root(qapp, tmp_path):
    """The entry script injects the repo root; the Controller exposes it so the
    Entry dialog / project RPC anchor default paths there instead of cwd (the
    .bat launcher cd's into scripts/, so cwd is the wrong base)."""
    injected = str(tmp_path / "repo_root")
    fixture = ControllerFixture(cache_dir=tmp_path, project_root=injected)
    assert fixture.ctrl.get_project_root() == injected


def test_get_project_root_falls_back_to_cwd_when_not_injected(qapp, tmp_path):
    """No injection (tests / `python -m` from the repo root) → cwd, the existing
    behaviour, so nothing regresses for callers that don't pass a root."""
    import os

    ctrl = Controller(
        state=State(SessionEnv(parameters=None, soc=None, soccfg=None)),
        registry=Registry(),
        view=None,
        bus=BaseEventBus(),
    )
    assert ctrl.get_project_root() == os.getcwd()
    ctrl.close()


# ---------------------------------------------------------------------------
# new_tab / close_tab
# ---------------------------------------------------------------------------


def test_close_drains_worker_and_owner_delivery_and_closes_admission(cf):
    owner_thread = threading.get_ident()
    delivered: list[tuple[object, int]] = []
    errors: list[Exception] = []
    callback_admission: list[Exception] = []

    def on_done(value: object) -> None:
        delivered.append((value, threading.get_ident()))
        try:
            cf.ctrl.run_background(lambda: "late", delivered.append, errors.append)
        except BackgroundAdmissionClosedError as exc:
            callback_admission.append(exc)

    cf.ctrl.run_background(lambda: "result", on_done, errors.append)
    # The submitted result producer has no blocker and must deliver during close.
    cf.ctrl.close(timeout_ms=30_000)

    assert delivered == [("result", owner_thread)]
    assert errors == []
    assert len(callback_admission) == 1
    cf.ctrl.close()
    with pytest.raises(BackgroundAdmissionClosedError):
        cf.ctrl.run_background(lambda: "new", delivered.append, errors.append)
    assert delivered == [("result", owner_thread)]


def test_close_timeout_keeps_admission_closed_and_can_be_retried(cf):
    release = threading.Event()
    started = threading.Event()
    delivered: list[object] = []
    errors: list[Exception] = []

    def compute() -> str:
        started.set()
        # The test releases compute in finally; only guard a stuck caller.
        if not release.wait(30):
            raise RuntimeError("test did not release worker")
        return "finished"

    cf.ctrl.run_background(compute, delivered.append, errors.append)
    try:
        # run_background has scheduled compute, which signals entry.
        assert started.wait(30)
        with pytest.raises(TimeoutError):
            cf.ctrl.close(timeout_ms=0)
        assert delivered == []
        with pytest.raises(BackgroundAdmissionClosedError):
            cf.ctrl.run_background(lambda: "new", delivered.append, errors.append)
    finally:
        release.set()
    # compute was released in finally and will post its terminal result.
    cf.ctrl.close(timeout_ms=30_000)
    assert delivered == ["finished"]
    assert errors == []
    cf.ctrl.close()


def test_new_tab_adds_entry_to_state(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    assert tab_id in cf.state.tabs
    assert cf.state.get_tab(tab_id).adapter is RecordingAdapter


def test_new_tab_unknown_adapter_raises(cf):
    with pytest.raises(KeyError):
        cf.ctrl.tab_control.new_tab("no_such_adapter")


def test_new_tab_returns_unique_ids(cf):
    t1 = cf.ctrl.tab_control.new_tab("fake")
    t2 = cf.ctrl.tab_control.new_tab("fake")
    assert t1 != t2


def test_close_tab_removes_from_state(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.ctrl.tab_control.close_tab(tab_id)
    assert tab_id not in cf.state.tabs


# ---------------------------------------------------------------------------
# cancel_analyze — agent-side teardown of an in-flight interactive analyze
# (BUG-2: without it, an interactive picker leaves is_analyzing set and the tab
# can never be closed; run.cancel can't reach the separate analyze handle).
# ---------------------------------------------------------------------------


def test_cancel_analyze_tears_down_picker_and_lets_tab_close(cf):
    tab_id, _token = _start_interactive_analysis(cf)
    assert cf.state.is_tab_analyzing(tab_id) is True
    # is_analyzing makes the tab busy, so closing it is rejected up front.
    with pytest.raises(RuntimeError, match="busy"):
        cf.ctrl.tab_control.close_tab(tab_id)

    cancelled = cf.ctrl.run_analyze_control.cancel_analyze(tab_id)

    assert cancelled is True
    # The View's interactive host is torn down (dual of mount_interactive_analysis).
    cf.view.unmount_interactive_analysis.assert_called_once_with(
        tab_id, restore_result=True
    )
    # is_analyzing cleared -> the tab is no longer busy and can be closed.
    assert cf.state.is_tab_analyzing(tab_id) is False
    cf.ctrl.tab_control.close_tab(tab_id)
    assert tab_id not in cf.state.tabs


def test_cancel_analyze_without_interactive_is_graceful(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    # No interactive analyze in flight -> graceful no-op (still unmounts defensively).
    assert cf.ctrl.run_analyze_control.cancel_analyze(tab_id) is False
    cf.view.unmount_interactive_analysis.assert_called_once_with(
        tab_id, restore_result=True
    )


# ---------------------------------------------------------------------------
# operation cancellation
# (ADR-0066): routes to the active op's OperationChannel; on stop, also
# runs op-taxonomy cancel teardown (op-taxonomy lives here, not in the View).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# cancellation capability (ADR-0066)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# start_run / run_finished flow
# ---------------------------------------------------------------------------


def test_start_run_sets_is_running(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    assert cf.state.is_tab_running(tab_id)
    _wait_for(lambda: not cf.state.is_tab_running(tab_id))  # cleanup


def test_start_run_passes_lowered_committed_state_cfg(cf):
    """start_run delivers values accepted from the tab cfg resource."""
    tab_id = cf.ctrl.tab_control.new_tab("fake")

    cfg = cf.ctrl.cfg_resources.lookup(tab_id)
    cfg.write({("reps",): 42})

    # Observe the payload at the worker-to-adapter boundary.
    captured: dict[str, RecordingCfg] = {}
    real_adapter = cf.state.get_tab(tab_id).adapter

    acquired = RunRecord(None, object())

    def _capture_run(accepted: RecordingCfg, *, context):
        captured["cfg"] = accepted
        assert isinstance(context.plots, Plots)
        return acquired

    spy = MagicMock(spec=RecordingAdapter)
    spy.capabilities = real_adapter.capabilities
    spy.experiment_tag = None
    spy.run.side_effect = _capture_run
    cf.state.get_tab(tab_id).adapter = spy

    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    _wait_for(lambda: not cf.state.is_tab_running(tab_id))

    assert captured["cfg"].reps == 42
    assert cf.ctrl.tab_control.get_tab_snapshot(tab_id).run.result is acquired


def test_start_run_emits_run_started(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    cf.bus.emit.assert_any_call(RunStartedPayload(tab_id=tab_id))
    _wait_for(lambda: not cf.state.is_tab_running(tab_id))


def test_run_finished_updates_tab_state(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    _wait_for(lambda: not cf.state.is_tab_running(tab_id))
    assert cf.state.get_tab(tab_id).run.result is not None


def test_run_finished_emits_run_finished(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    _wait_for(lambda: not cf.state.is_tab_running(tab_id))
    cf.bus.emit.assert_any_call(
        RunFinishedPayload(tab_id=tab_id, outcome="finished"),
    )


def test_run_finished_calls_refresh_tab(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    _wait_for(lambda: not cf.state.is_tab_running(tab_id))
    cf.bus.emit.assert_any_call(
        TabContentChangedPayload(tab_id, TabContentFact.RUN_RESULT_COMMITTED)
    )


@pytest.mark.parametrize("source", ["run", "stopped", "load"])
def test_result_commit_survives_analysis_preparation_failure(
    cf, monkeypatch, source, tmp_path
):
    tab_id = cf.ctrl.tab_control.new_tab("fake")

    def fail_params(*_args):
        raise ValueError("analysis defaults unavailable")

    metadata = historical_metadata().model_copy(
        update={"experiment": RecordingAdapter.spec.tag}
    )
    loaded = RunRecord(
        RecordingCfg(), RecordingResult(), metadata.model_dump(mode="json")
    )

    def run(cfg: RecordingCfg, *, context: RunContext):
        if source == "stopped":
            entered.set()
            # Stop assertions release the accepted run in finally.
            if not release.wait(30):
                raise RuntimeError("test did not release partial run")
        return dataclasses.replace(loaded, cfg=cfg)

    cf.state.get_tab(tab_id).adapter = Adapter(
        spec=RecordingAdapter.spec,
        make_form=RecordingAdapter.make_form,
        run=run,
        guide=None,
        analysis=Analysis(fn=RecordingAdapter.analyze, options=fail_params),
    )
    cf.state.update_tab_analyze_param_instance(tab_id, object())
    facts = []
    cf.bus.subscribe(TabContentChangedPayload, facts.append)
    if source != "load":
        terminal = []
        cf.bus.subscribe(RunFinishedPayload, terminal.append)
        entered, release = threading.Event(), threading.Event()

        cf.ctrl.run_analyze_control.start_run(tab_id)
        if source == "stopped":
            try:
                _wait_for(entered.is_set)
                cf.ctrl.run_analyze_control.cancel_run()
            finally:
                release.set()
        _wait_for(lambda: not cf.state.is_tab_running(tab_id))
        assert terminal == [
            RunFinishedPayload(
                tab_id=tab_id,
                outcome="finished",
            )
        ]
        assert cf.ctrl.tab_control.get_tab_snapshot(tab_id).run.stop_requested is (
            source == "stopped"
        )
        expected_fact = TabContentFact.RUN_RESULT_COMMITTED
        cf.view.notify_diagnostic.assert_any_call(
            "error",
            "Analysis preparation failed",
            "Run result retained. Analysis preparation failed: analysis defaults unavailable",
        )
    else:
        path = tmp_path / "loaded.hdf5"
        prepared = prepare_run_data(
            loaded, spec=RecordingAdapter.spec, comment="history"
        )
        save(path, prepared.to_container(metadata.model_dump(mode="json")))
        outcome = cf.ctrl.run_analyze_control.load_tab_result(tab_id, str(path))
        assert outcome.analysis_error == "analysis defaults unavailable"
        assert outcome.has_analyze_params is False
        expected_fact = TabContentFact.LOADED_RESULT_COMMITTED
    snapshot = cf.ctrl.tab_control.get_tab_snapshot(tab_id)
    assert snapshot.run.result is not None
    if source == "load":
        assert snapshot.run.result is not None
        assert snapshot.run.result.result == loaded.result
        assert RunMetadataContent(snapshot.run.result.metadata).project() == metadata
    assert snapshot.analysis.params is None
    assert snapshot.analysis.result is None
    assert snapshot.post_analysis.result is None
    assert facts == [TabContentChangedPayload(tab_id, expected_fact)]


def test_run_finished_skips_analyze_init_for_non_analysis_adapter(cf):
    """flux_dep / power_dep adapters declare ``analysis=AnalysisMode.NONE`` and have
    no analyze step; run-finished must not route them into analyze-params init
    (whose base impl is a Fast-Fail raise). Regression: previously this raised
    NotImplementedError and surfaced as an error dialog at the end of every run.
    """
    from zcu_tools.gui.app.measure.adapter import AdapterCapabilities, AnalysisMode

    tab_id = cf.ctrl.tab_control.new_tab("fake")
    no_analysis = MagicMock(spec=RecordingAdapter)
    no_analysis.run.return_value = RunRecord(
        None, object()
    )  # any non-NO_RESULT run result
    no_analysis.capabilities = AdapterCapabilities(analysis=AnalysisMode.NONE)
    no_analysis.experiment_tag = None
    no_analysis.get_analyze_params.side_effect = NotImplementedError(
        "declares no analysis support"
    )
    cf.state.get_tab(tab_id).adapter = no_analysis

    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    _wait_for(lambda: not cf.state.is_tab_running(tab_id))
    # The non-analysis adapter's analyze-params builder is never touched, so the
    # run completes without surfacing an error dialog.
    no_analysis.get_analyze_params.assert_not_called()
    assert not cf.view.show_error_dialog.called
    cf.bus.emit.assert_any_call(
        TabContentChangedPayload(tab_id, TabContentFact.RUN_RESULT_COMMITTED)
    )


# ---------------------------------------------------------------------------
# run_failed flow
# ---------------------------------------------------------------------------


def test_run_failed_shows_status_message(cf):
    bad_adapter = MagicMock(spec=RecordingAdapter)
    bad_adapter.experiment_tag = None
    bad_adapter.run.side_effect = RuntimeError("boom")
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.state.get_tab(tab_id).adapter = bad_adapter

    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    _wait_for(lambda: not cf.state.is_tab_running(tab_id))
    assert cf.view.show_error_dialog.called
    msg = cf.view.show_error_dialog.call_args[0][1]
    assert "boom" in msg


def test_run_failed_clears_run_lock(cf):
    bad_adapter = MagicMock(spec=RecordingAdapter)
    bad_adapter.experiment_tag = None
    bad_adapter.run.side_effect = RuntimeError("oops")
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.state.get_tab(tab_id).adapter = bad_adapter

    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    _wait_for(lambda: not cf.state.is_tab_running(tab_id))
    assert cf.state.is_run_active() is False


# ---------------------------------------------------------------------------
# Duplicate start_run guard
# ---------------------------------------------------------------------------


def test_start_run_while_running_raises(cf):
    slow = MagicMock(spec=RecordingAdapter)
    ev = threading.Event()
    slow.run.side_effect = lambda *a, **kw: ev.wait()

    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.state.get_tab(tab_id).adapter = slow
    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )

    try:
        assert cf.state.is_tab_running(tab_id)
        other_tab_id = cf.ctrl.tab_control.new_tab("fake")
        with pytest.raises(OperationConflictError, match="run is active"):
            cf.ctrl.run_analyze_control.start_run(
                other_tab_id,
            )
    finally:
        ev.set()
        _wait_for(lambda: not cf.state.is_tab_running(tab_id))


def test_start_run_while_device_setup_active_raises(cf, monkeypatch):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    devices = cf.ctrl.device_control
    cf.ctrl.session_services.device.register_device(
        "flux", FakeDevice(address="fake", fast_mode=True)
    )
    info = devices.get_device_info("flux")
    assert info is not None
    entered = threading.Event()
    release = threading.Event()
    original_setup = FakeDevice.setup

    def setup(device, info, *, progress=True, stop_event=None):
        entered.set()
        # The test's finally releases the admitted external driver call.
        assert release.wait(30), "device setup was not released"
        return original_setup(device, info, progress=progress, stop_event=stop_event)

    monkeypatch.setattr(FakeDevice, "setup", setup)
    token = devices.start_setup_device(SetupDeviceRequest("flux", info))
    try:
        _wait_for(entered.is_set)
        with pytest.raises(OperationConflictError, match="device is active"):
            cf.ctrl.run_analyze_control.start_run(tab_id)
    finally:
        release.set()
        # Release guarantees worker completion; this public close joins owner delivery.
        cf.ctrl.close(timeout_ms=30_000)
    terminal = cf.ctrl.operation_control.await_operation(token, 0)
    assert terminal.outcome is not None
    assert terminal.outcome.status == "finished"


def test_unselected_context_rejects_real_run(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.state.set_context(
        dataclasses.replace(
            cf.state.session_env,
            active_label="",
            readiness=ContextReadiness.EMPTY,
            parameters=None,
        )
    )

    with pytest.raises(RuntimeError, match="active file-backed context"):
        cf.ctrl.run_analyze_control.start_run(
            tab_id,
        )


@dataclass
class _LoadedAnalyzeParams:
    threshold: float


def test_load_tab_result_allows_unselected_context_without_soc_and_initializes_analyze(
    cf,
    tmp_path,
):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.state.set_context(
        dataclasses.replace(
            cf.state.session_env,
            soc=None,
            soccfg=None,
            active_label="",
            readiness=ContextReadiness.EMPTY,
            parameters=None,
        )
    )
    loaded = RunRecord(None, object(), historical_metadata().model_dump(mode="json"))
    adapter = MagicMock()
    # This isolated host collaborator advertises the same Load admission as a value.
    from zcu_tools.gui.app.measure.adapter import AdapterCapabilities

    adapter.capabilities = AdapterCapabilities(load_data=True)
    adapter.experiment_tag = "test/load"
    adapter.restore.return_value = RestoredRun(loaded, None)
    adapter.get_analyze_params.return_value = _LoadedAnalyzeParams(threshold=0.7)
    cf.state.get_tab(tab_id).adapter = adapter
    cf.bus.emit.reset_mock()

    path = tmp_path / "loaded.hdf5"
    metadata = write_native_file(path)
    outcome = cf.ctrl.run_analyze_control.load_tab_result(tab_id, str(path))

    assert cf.state.get_tab(tab_id).run.result is loaded
    assert cf.state.get_tab(tab_id).run.source_path == str(path)
    assert cf.state.get_tab(tab_id).analysis.params == _LoadedAnalyzeParams(
        threshold=0.7
    )
    stored = adapter.restore.call_args.args[0]
    assert metadata_from_container(stored) == metadata
    assert outcome.has_analyze_params is True
    cf.bus.emit.assert_any_call(
        TabContentChangedPayload(tab_id, TabContentFact.LOADED_RESULT_COMMITTED)
    )


def test_run_rejected_while_soc_connect_lease_active(cf, monkeypatch):
    from zcu_tools import qick_remote
    from zcu_tools.gui.session.services.connection import ConnectRemoteRequest

    tab_id = cf.ctrl.tab_control.new_tab("fake")
    entered = threading.Event()
    release = threading.Event()
    soccfg = load_soccfg()

    def connect(ip: str, port: int):
        assert (ip, port) == ("offline-board", 1234)
        entered.set()
        # The test's finally releases this external connection attempt.
        assert release.wait(30), "SoC connection was not released"
        return soccfg, soccfg

    monkeypatch.setattr(qick_remote, "make_soc_proxy", connect)
    token = cf.ctrl.soc_control.start_connect(
        ConnectRemoteRequest("offline-board", 1234)
    )
    try:
        _wait_for(entered.is_set)
        with pytest.raises(OperationConflictError, match="soc is active"):
            cf.ctrl.run_analyze_control.start_run(tab_id)
    finally:
        release.set()
        cf.ctrl.close(timeout_ms=30_000)
    terminal = cf.ctrl.operation_control.await_operation(token, 0)
    assert terminal.outcome is not None
    assert terminal.outcome.status == "finished"


def test_device_connect_updates_state_and_presents_ui_feedback(
    cf: ControllerFixture,
):
    """A synthetic hardware driver connects through the public control facet."""
    token = cf.ctrl.device_control.start_connect_device(
        ConnectDeviceRequest(type_name="YOKOGS200", name="flux", address="addr")
    )
    _wait_for(
        lambda: (
            cf.ctrl.operation_control.await_operation(token, 0).reason == "completed"
        )
    )

    dev = cf.state.get_device("flux")
    assert dev is not None and dev.status is DeviceStatus.CONNECTED
    cf.view.show_status_message.assert_any_call("Device connected: flux")

    cf.ctrl.device_control.start_disconnect_device(
        DisconnectDeviceRequest(name="flux", remember=False)
    )
    _wait_for(lambda: cf.state.get_device("flux") is None)
    cf.view.show_status_message.assert_any_call("Device disconnected: flux")


def test_run_completion_prepares_pure_tab_snapshot(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    _wait_for(lambda: not cf.state.is_tab_running(tab_id))

    snapshot = cf.ctrl.tab_control.get_tab_snapshot(tab_id)

    assert snapshot.interaction.has_run_result is True
    assert snapshot.analysis is not None
    assert snapshot.analysis.params is not None


def test_cfg_edit_publishes_without_full_tab_interaction_rebuild(cf):

    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cfg = cf.ctrl.cfg_resources.lookup(tab_id)
    published = []
    cfg.subscribe(lambda: published.append(cfg.input))
    cf.bus.emit.reset_mock()
    cfg.write({("reps",): 42})
    assert cf.bus.emit.call_args_list == []
    assert len(published) == 1


def test_local_analyze_and_post_params_emit_precise_zero_reaction_facts(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.bus.emit.reset_mock()

    cf.ctrl.update_tab_analyze_param_instance(tab_id, object())
    cf.ctrl.update_tab_post_analyze_param_instance(tab_id, object())

    facts = [
        call.args[0].fact
        for call in cf.bus.emit.call_args_list
        if isinstance(call.args[0], TabInteractionChangedPayload)
    ]
    assert facts == [
        TabInteractionFact.ANALYZE_PARAMS_CHANGED,
        TabInteractionFact.POST_ANALYZE_PARAMS_CHANGED,
    ]


def test_tab_cfg_reset_restores_adapter_default_on_same_resource(cf):
    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cfg = cf.ctrl.cfg_resources.lookup(tab_id)
    cfg.write({("reps",): 123})
    cfg.reset()
    assert cf.state.get_tab(tab_id).cfg is cfg
    assert cfg.input.data["reps"] == 100


def test_reset_tab_cfg_while_running_raises(cf):
    slow = MagicMock(spec=RecordingAdapter)
    ev = threading.Event()
    slow.run.side_effect = lambda *a, **kw: ev.wait()

    tab_id = cf.ctrl.tab_control.new_tab("fake")
    cf.state.get_tab(tab_id).adapter = slow
    cf.ctrl.run_analyze_control.start_run(
        tab_id,
    )
    try:
        assert cf.state.is_tab_running(tab_id)

        from zcu_tools.gui.app.measure.services.form_contracts import (
            CfgPreconditionError,
        )

        cfg = cf.ctrl.cfg_resources.lookup(tab_id)
        with pytest.raises(CfgPreconditionError, match="blocked"):
            cfg.reset()
    finally:
        ev.set()
        _wait_for(lambda: not cf.state.is_tab_running(tab_id))


def test_get_adapter_names_includes_fake(cf):
    assert "fake" in cf.ctrl.get_adapter_names()


def test_get_adapter_names_preserves_injected_order(cf):
    assert cf.ctrl.get_adapter_names() == ["fake", "interactive"]


def test_restore_corrupt_file_is_visible_to_user(cf, tmp_path):
    """A corrupt / wrong-version state file → defaults + a user-visible error."""
    cf.caretaker.state_path.parent.mkdir(parents=True, exist_ok=True)
    cf.caretaker.state_path.write_text("{ not valid json", encoding="utf-8")

    cf.ctrl.restore_all()

    title, _ = cf.view.show_error_dialog.call_args.args
    assert title == "Settings restore failed"
