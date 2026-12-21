"""Measure composition uses one fixed form authority through Run and restoration."""

from contextlib import nullcontext
from dataclasses import dataclass

import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.cfg_model import ConfigBase, Expr, PulseCfg, Template
from zcu_tools.experiment import AxesSpec, ZSpec
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
)
from zcu_tools.gui.app.measure.events.run import RunFinishedPayload
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.form import FormValue
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.gui.session.ports import OperationConflictError
from zcu_tools.gui.session.types import ContextReadiness

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._context_reads import capture_focus
from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._live_form import LiveBiasAdapter, other_hardware_operation
from tests.gui.app.measure._record_support import require_record, require_target
from tests.gui.app.measure.remote._helpers import Fixture


class TraceCfg(ConfigBase):
    """One concrete cfg field is both displayed and executed."""

    amount: float = 1.0


@dataclass
class TraceResult:
    value: TraceCfg


def TraceAdapter_make_form(ctx: FormContext) -> Form[TraceCfg]:
    del ctx
    return Form(TraceCfg, {"amount": Expr("general.ext.amount")})


def TraceAdapter_run(
    cfg: TraceCfg, *, context: RunContext
) -> RunRecord[TraceCfg, TraceResult]:
    return RunRecord(cfg=cfg, result=TraceResult(cfg))


TraceAdapter = Adapter(
    spec=AxesSpec(
        axes=(),
        z=ZSpec("value", "data", ""),
        result_type=TraceResult,
        cfg_type=TraceCfg,
        tag="test/TraceAdapter",
    ),
    make_form=TraceAdapter_make_form,
    run=TraceAdapter_run,
    guide=None,
    analysis=None,
    post_analysis=None,
)


class FactoryCfg(ConfigBase):
    """A synthetic optional module exposes template binding at tab creation."""

    pulse: PulseCfg | None = None
    amount: float = 1.0


@pytest.mark.parametrize(
    ("command", "failure"),
    [("reset", "template"), ("reset", "factory"), ("refresh_sources", "factory")],
)
def test_tab_factory_errors_surface_at_use_and_reset_keeps_live_form(
    tmp_path,
    qapp: QApplication,
    failure: str,
    command: str,
) -> None:
    broken = True

    @dataclass
    class FactoryResult:
        value: float = 0.0

    def FactoryAdapter_make_form(ctx: FormContext) -> Form[FactoryCfg]:
        del ctx
        if broken:
            if failure == "factory":
                raise RuntimeError("factory source failed")
            return Form(FactoryCfg, {"pulse": Template("missing")})
        return Form(FactoryCfg, {"amount": 3.0})

    FactoryAdapter = Adapter(
        spec=AxesSpec(
            axes=(),
            z=ZSpec("value", "data", ""),
            result_type=FactoryResult,
            cfg_type=FactoryCfg,
            tag="test/FactoryAdapter",
        ),
        make_form=FactoryAdapter_make_form,
        run=lambda cfg, *, context: RunRecord(cfg=cfg, result=FactoryResult()),
        guide=None,
        analysis=None,
        post_analysis=None,
    )

    application = Fixture(headless=True, project_root=str(tmp_path / "project"))
    application.registry.register("factory", FactoryAdapter)
    error = ValueError if failure == "template" else RuntimeError
    match = "factory.*pulse" if failure == "template" else "factory source failed"
    try:
        before_tabs = application.ctrl.tab_control.list_tab_ids()
        with pytest.raises(error, match=match):
            application.ctrl.tab_control.new_tab("factory")
        assert application.ctrl.tab_control.list_tab_ids() == before_tabs
        broken = False
        tab_id = application.ctrl.tab_control.new_tab("factory")
        resource = application.ctrl.cfg_resources.lookup(tab_id)
        resource.write({("amount",): 7.0})
        state, env, authored = resource.editor_state, resource.env, resource.input.data
        notifications: list[FormValue] = []
        resource.subscribe(
            lambda: notifications.append(resource.preview().values[("amount",)])
        )
        recapture = resource.reset if command == "reset" else resource.refresh_sources
        broken = True
        with pytest.raises(error, match=match):
            recapture()
        assert resource.editor_state is state
        assert resource.env is env
        assert resource.input.data == authored
        assert resource.result() == FactoryCfg(amount=7.0)
        assert notifications == []
        broken = False
        recapture()
        expected = 3.0 if command == "reset" else 7.0
        assert resource.result() == FactoryCfg(amount=expected)
        assert notifications == [expected]
    finally:
        application.stop()
        for tab_id in tuple(application.ctrl.tab_control.list_tab_ids()):
            application.ctrl.tab_control.close_tab(tab_id)


@pytest.mark.parametrize("action", ["refresh", "defaults"])
@pytest.mark.parametrize("situation", ["success", "read-failure", "occupied"])
def test_form_actions_read_devices_without_context(
    tmp_path, qapp: QApplication, action: str, situation: str
) -> None:
    app = Fixture(headless=True, project_root=str(tmp_path), empty_project=True)
    app.registry.register("live-bias", LiveBiasAdapter)
    ctrl = app.ctrl
    bias = SnapshotDevice()
    ctrl.session_services.device.register_device("bias", bias)
    try:
        assert ctrl.get_session_env().readiness is ContextReadiness.EMPTY
        tab = ctrl.tab_control.new_tab("live-bias")
        cfg = ctrl.cfg_resources.lookup(tab)
        before = cfg.input
        sources = cfg.env
        assert bias.events == ["read"]  # Registration only; Open did not read.
        bias.events.clear()
        bias.value = 0.75
        recapture = cfg.refresh_sources if action == "refresh" else cfg.reset

        if situation == "success":
            recapture()
            assert bias.events == ["read"]
            assert cfg.env is not sources
            assert cfg.env.devices["bias"].model_dump()["value"] == 0.75
            if action == "refresh":
                assert cfg.input.data == before.data
                assert cfg.input.selections == before.selections
            else:
                assert cfg.input.data["sweep"] == {
                    "kind": "linrange",
                    "start": 0.75,
                    "stop": 2.0,
                    "n": 3,
                }
            return

        if situation == "occupied":
            hold = ctrl.session_services.runner.inline(other_hardware_operation("run"))
            error = OperationConflictError
            code = "device_busy"
        else:
            bias.read_failure = OSError("synthetic timeout")
            hold = nullcontext()
            error = FailedPreconditionError
            code = "device_read_failed"
        with hold, pytest.raises(error) as refusal:
            recapture()

        assert refusal.value.reason_code == code
        assert bias.events == ([] if situation == "occupied" else ["read"])
        assert cfg.env is sources
        assert cfg.input.data == before.data
        assert cfg.input.selections == before.selections
    finally:
        app.stop()
        for tab in ctrl.tab_control.list_tab_ids():
            ctrl.tab_control.close_tab(tab)


def test_open_edit_run_and_reset_use_public_form_authority(
    tmp_path,
    qapp: QApplication,
) -> None:
    application = Fixture(headless=True, project_root=str(tmp_path / "project"))
    application.registry.register("trace", TraceAdapter)
    parameters = capture_focus(application.ctrl.context_control)
    application.ctrl.context_control.set_parameter(
        require_target(parameters), "general.ext.amount", 2.0
    )
    try:
        tab_id = application.ctrl.tab_control.new_tab("trace")
        resource = application.ctrl.cfg_resources.lookup(tab_id)
        resource.write({("amount",): {"expr": "general.ext.amount * 3"}})
        application.ctrl.context_control.set_parameter(
            require_target(parameters), "general.ext.amount", 5.0
        )
        assert resource.result() == TraceCfg(amount=6.0)
        assert resource.preview().values[("amount",)] == 6.0
        finished: list[RunFinishedPayload] = []

        def terminal(payload: RunFinishedPayload) -> None:
            if payload.tab_id == tab_id:
                finished.append(payload)

        subscription = application.bus.subscribe(RunFinishedPayload, terminal)
        try:
            application.ctrl.run_analyze_control.start_run(tab_id)
            # The admitted trace adapter returns and publishes RunFinishedPayload.
            qt_until(lambda: bool(finished), label="form authority run terminal")
        finally:
            subscription.unsubscribe()
        assert finished, "Run must reach a terminal notification before timeout"
        assert not application.state.is_run_active()
        assert require_record(
            application.state.get_tab(tab_id).run
        ).result == TraceResult(TraceCfg(amount=6.0))
        resource.reset()
        assert resource.result() == TraceCfg(amount=5.0)
        resource.write({("amount",): {"expr": "unfinished +"}})
    finally:
        application.stop()
        for tab_id in tuple(application.ctrl.tab_control.list_tab_ids()):
            application.ctrl.tab_control.close_tab(tab_id)


def test_factory_reads_the_devices_of_its_own_capture(
    tmp_path, qapp: QApplication
) -> None:
    seen: list[float] = []

    def make_form(ctx: FormContext) -> Form[TraceCfg]:
        seen.append(ctx.devices["bias"].model_dump()["value"])
        return Form(TraceCfg, {})

    app = Fixture(headless=True, project_root=str(tmp_path), empty_project=True)
    app.registry.register(
        "bias-text",
        Adapter(
            spec=TraceAdapter.spec,
            make_form=make_form,
            run=TraceAdapter_run,
            guide=None,
            analysis=None,
            post_analysis=None,
        ),
    )
    ctrl = app.ctrl
    bias = SnapshotDevice()
    bias.value = 0.25
    ctrl.session_services.device.register_device("bias", bias)
    try:
        tab = ctrl.tab_control.new_tab("bias-text")
        cfg = ctrl.cfg_resources.lookup(tab)
        bias.value = 0.5
        cfg.refresh_sources()
        bias.value = 0.75
        cfg.reset()
        assert seen == [0.25, 0.5, 0.75]
    finally:
        app.stop()
        for tab in ctrl.tab_control.list_tab_ids():
            ctrl.tab_control.close_tab(tab)
