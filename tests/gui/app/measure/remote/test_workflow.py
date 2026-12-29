"""Workflow RPC uses the shared headless facet, not the selected GUI pane."""

import base64
from collections.abc import Mapping

import pytest
from pydantic import BaseModel, ConfigDict, create_model
from zcu_tools.cfg_model import ConstWaveformCfg, PulseSpec
from zcu_tools.experiment.workflows import (
    Live,
    WorkflowEnv,
    workflow,
)
from zcu_tools.gui.app.measure.adapter import SessionEnv
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.services.workflow_attachment import WorkflowAttachment
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.form import FormEnv, FormModel, FormPath, InputConverter, Option
from zcu_tools.gui.form_adapter import ModuleInputField
from zcu_tools.gui.remote.errors import RemoteError
from zcu_tools.gui.remote.rpc_endpoint import ClientLink
from zcu_tools.mcp.measure.session import GuiRpcError
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.simulators.environment import white_noise

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._context_reads import capture_focus
from tests.gui._png import png_size, reading_png_size
from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._operation_plots import attachment as plot_attachment
from tests.gui.app.measure._workflow_ask import AskAuthor, Decision
from tests.mcp.measure._support import make_client
from tests.program._profiles import load_soccfg
from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry

from ._form_rpc import FormRpc, ImmediateScheduler

RUN_ID = "21ed5156dc9b441a8b5cda3cf26633f7"


class Values(FormModel):
    value: int = 3


class Native(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    value: int = 3


@workflow("synthetic", "Synthetic RPC forms, plots and records")
async def script(env: WorkflowEnv[None], plan: Native, tun: Live[Native]) -> None:
    figure, axes = env.plots.subplots(num="trend")
    axes.plot([0, 1], [plan.value, tun.current.value])
    figure.show()
    await env.wait_until(env.started_at)
    env.commit(Native(value=tun.current.value))


@pytest.fixture
def workflow_rpc(qapp, tmp_path):
    controller = Controller(
        State(SessionEnv(parameters=None, soc=None, soccfg=None)),
        Registry(),
        None,
        BaseEventBus(),
        project_root=str(tmp_path),
    )
    entry = ResultEntry.create(
        "synthetic",
        result_root=tmp_path / "result",
        database_root=tmp_path / "database",
    )
    entry.new_point("source", description="synthetic")
    controller.session_services.context.install_entry(entry)
    controller.session_services.context.use_point("source")
    board = white_noise(load_soccfg(), std_adc=1.0, seed=None, routes=((0, 0),))
    controller.session_services.soc_connection.install_soc(board.soc, board.soccfg)
    facet = controller.workflow_control()
    facet.configure(
        (
            WorkflowAttachment(
                script=script,
                plan_model=Values,
                knobs_model=Values,
                plan_to_cfg=lambda form, env, snapshot: Native(value=form.value),
                knobs_to_cfg=lambda form: Native(value=form.value),
                seed=lambda plan, form: None,
            ),
        )
    )
    remote = RemoteControlAdapter(
        controller, ControlOptions(port=0), ImmediateScheduler()
    )
    rpc = FormRpc(remote)
    try:
        yield controller, rpc
    finally:
        for tab in facet.tabs():
            if tab.busy and tab.run_id is not None:
                facet.stop(tab.run_id)
        controller.close()
        for tab in facet.tabs():
            facet.close(tab.tab_id)
        remote.on_client_close(rpc.link, on_owner_thread=True)
        qapp.processEvents()


@pytest.fixture
def pulse_workflow(workflow_rpc):
    controller, rpc = workflow_rpc
    pulse = ModuleInputField(PulseSpec, nullable=True)

    class PulseValues(Values):
        @classmethod
        def options(cls, env: FormEnv) -> Mapping[FormPath, tuple[Option, ...]]:
            return {("drive",): pulse.options(env)}

        @classmethod
        def converters(cls, env: FormEnv) -> Mapping[FormPath, InputConverter]:
            return {("drive",): pulse.converter(env)}

    model = create_model(
        "PulseValuesModel", __base__=PulseValues, drive=(pulse.annotation, None)
    )
    controller.workflow_control().configure(
        (
            WorkflowAttachment(
                script=script,
                plan_model=model,
                knobs_model=model,
                plan_to_cfg=lambda form, env, snapshot: Native(value=form.value),
                knobs_to_cfg=lambda form: Native(value=form.value),
                seed=lambda plan, form: None,
            ),
        )
    )
    registry = registry_state()
    try:
        register_fakes()
        context = controller.context_control
        context.add_component("Q1", "fake/drive/a", {}, point="source")
        target = capture_focus(context).target
        assert target is not None

        def set_pulse(freq: float) -> None:
            context.set_module(
                target,
                "Q1.pi",
                PulseSpec(
                    ch=0,
                    nqz=1,
                    freq=freq,
                    gain=0.2,
                    waveform=ConstWaveformCfg(length=0.1),
                ),
            )

        set_pulse(100)
        tab = result(rpc, "workflow.open", name="synthetic")["tab_id"]
        yield rpc, tab, set_pulse
    finally:
        restore_registry(registry)


def test_refresh_keeps_both_drafts_and_defaults_replaces_them(pulse_workflow):
    rpc, tab, set_pulse = pulse_workflow
    plan = {"kind": "workflow", "tab_id": tab, "form": "plan"}
    knobs = {**plan, "form": "tunables"}
    select = {"path": ["drive"], "select": "Q1.pi"}
    result(
        rpc, "draft.edit", target=plan, ops=[select, {"path": ["value"], "value": "x"}]
    )
    result(rpc, "draft.edit", target=knobs, ops=[{"path": ["value"], "value": 9}])
    set_pulse(200)

    def frequency():
        return result(rpc, "draft.describe", target=plan, path=["drive", "freq"])

    assert frequency()["value"] == 100
    refreshed = result(rpc, "workflow.refresh_sources", tab_id=tab)
    assert frequency()["value"] == 200
    for form, target in (("plan", plan), ("tunables", knobs)):
        read = result(rpc, "draft.read", target=target)
        assert read == {"path": [], **refreshed[form]}
    assert refreshed["plan"]["input"] == {"value": "x", "drive": "Q1.pi"}
    assert [row["path"] for row in refreshed["plan"]["errors"]] == [["value"]]
    assert refreshed["tunables"]["input"]["value"] == 9

    defaults = {
        "input": {"value": 3},
        "values": [{"path": ["value"], "value": 3}, {"path": ["drive"], "value": None}],
        "errors": [],
    }
    assert result(rpc, "workflow.reset_cfg", tab_id=tab) == {
        "plan": defaults,
        "tunables": defaults,
    }


@pytest.mark.parametrize("method", ["workflow.refresh_sources", "workflow.reset_cfg"])
def test_running_workflow_blocks_replacing_any_workflow_drafts(workflow_rpc, method):
    controller, rpc = workflow_rpc
    controller.session_services.device.register_device("bias", SnapshotDevice())
    controller.workflow_control().configure((AskAuthor().attachment(),))
    tab, idle = (
        result(rpc, "workflow.open", name="asking")["tab_id"] for _ in range(2)
    )
    result(rpc, "workflow.start", tab_id=tab, run_id=RUN_ID)
    for refused, reason in ((tab, "invalid_run_state"), (idle, "device_busy")):
        target = {"kind": "workflow", "tab_id": refused, "form": "tunables"}
        result(rpc, "draft.edit", target=target, ops=[{"path": ["value"], "value": 7}])
        error = rpc.call(method, {"tab_id": refused})["error"]
        assert (error["code"], error["reason"]) == ("precondition_failed", reason)
        assert result(rpc, "draft.read", target=target)["input"] == {"value": 7}
    unknown = rpc.call(method, {"tab_id": "missing"})["error"]
    assert unknown["code"] == "invalid_params"


def test_workflow_module_draft_ops_stop_at_refusal_and_report_form_errors(
    pulse_workflow,
):
    rpc, tab, _ = pulse_workflow
    target = {"kind": "workflow", "tab_id": tab, "form": "plan"}
    select = {"path": ["drive"], "select": "Q1.pi"}
    copy = {"path": ["drive"], "command": "to_inline"}
    expr = {"expr": "1 / 0"}
    ops = [select, copy, {"path": ["drive", "gain"], "value": expr}]
    path = ["drive", "unknown"]
    rejected = rpc.call(
        "draft.edit", {"target": target, "ops": [*ops, {"path": path, "value": 2}]}
    )["error"]
    assert rejected["code"] == "invalid_params"
    assert rejected["reason"] == "form_path"
    assert "ops[3]" in rejected["message"]
    assert rejected["data"]["form_path"] == path
    kept = result(rpc, "draft.read", target=target)
    assert kept["input"]["drive"]["gain"] == expr
    branch_value = {"path": ["drive"], "value": None}
    rejected = rpc.call("draft.edit", {"target": target, "ops": [branch_value]})[
        "error"
    ]
    assert rejected["code"] == "invalid_params"
    assert "ops[0]" in rejected["message"]
    assert rejected["data"]["path"] == ["drive"]
    assert result(rpc, "draft.read", target=target) == kept

    result(rpc, "draft.edit", target=target, ops=[select])
    assert result(rpc, "draft.read", target=target, path=["drive"])["input"] == "Q1.pi"
    gain = result(rpc, "draft.describe", target=target, path=["drive", "gain"])
    assert gain["readonly"] and gain["source"]["selector_path"] == ["drive"]
    change = result(rpc, "draft.edit", target=target, ops=ops[1:])
    read = result(rpc, "draft.read", target=target, path=["drive", "gain"])
    assert read["input"] == expr
    assert [error["path"] for error in read["errors"]] == [["drive", "gain"]]
    assert change == {"changed": True, "errors": read["errors"]}
    assert result(rpc, "draft.read", target=target)["errors"] == change["errors"]


def result(rpc, method, **params):
    reply = rpc.call(method, params)
    assert reply["ok"], reply
    return reply["result"]


def test_live_workflow_blocks_shutdown_and_cancels_by_generic_handle(workflow_rpc):
    controller, rpc = workflow_rpc
    controller.workflow_control().configure((AskAuthor().attachment(),))
    tab = result(rpc, "workflow.open", name="asking")["tab_id"]
    token = result(rpc, "workflow.start", tab_id=tab, run_id=RUN_ID)["operation_id"]
    # The author waits at Ask until answered or stopped; it cannot finish on its own.
    qt_until(
        lambda: controller.workflow_control().pending_question(RUN_ID) is not None,
        label="workflow reaches the pending question",
    )
    assert controller.active_operation_count() == 1
    for discard in (False, True):
        reply = rpc.call("app.shutdown", {"discard_unsaved": discard})
        assert reply.get("error", {}).get("reason") == "busy", reply
    (operation,) = result(rpc, "operation.active")["operations"]
    assert operation.pop("elapsed_s") >= 0
    assert "asking" in operation.pop("doing")
    assert operation == {"op": token, "tab": tab, "kind": "workflow", "by": "agent"}
    assert result(rpc, "operation.cancel", operation_id=token) == {
        "status": "cancelling"
    }
    # Stop releases the pending Ask; wait for the corresponding owner delivery.
    qt_until(lambda: controller.active_operation_count() == 0, label="workflow stop")
    assert result(rpc, "operation.await", operation_id=token) == {
        "reason": "completed",
        "status": "cancelled",
    }
    assert result(rpc, "operation.active") == {"operations": []}


def test_mcp_status_question_envelope_and_answer_share_native_operation(
    workflow_rpc, tmp_path
):
    controller, rpc = workflow_rpc
    author = AskAuthor()
    controller.workflow_control().configure((author.attachment(),))

    def respond(method, params):
        reply = rpc.call(method, params)
        if not reply["ok"]:
            from zcu_tools.gui.remote.errors import RemoteError

            error = reply["error"]
            raise RemoteError(
                error["code"],
                error["message"],
                reason=error.get("reason"),
                data=error.get("data"),
            )
        return reply["result"]

    client = make_client(tmp_path, respond)
    try:
        tab = client.call("workflow_open", {"name": "asking"})["tab_id"]
        started = client.call("workflow_start", {"tab_id": tab, "run_id": RUN_ID})
        # Pending Ask is read-only status, not a terminal owner notification.
        qt_until(
            lambda: controller.workflow_control().pending_question(RUN_ID) is not None,
            label="MCP pending Ask",
        )
        status = client.call("workflow_status", {"run_id": RUN_ID})
        question = status.get("pending_question")
        assert question is not None, "Status must expose the native question envelope"
        assert question["question_type"] == "Choose"
        assert question["question"] == {
            "question_type": "authored evidence",
            "point": 4,
        }
        assert question["answer_schema"]["properties"]["value"]["type"] == "integer"
        from zcu_tools.mcp.measure.session import GuiRpcError

        with pytest.raises(GuiRpcError) as invalid:
            client.call(
                "workflow_answer",
                {
                    "run_id": RUN_ID,
                    "request_id": question["request_id"],
                    "answer": {"value": "bad"},
                },
            )
        assert invalid.value.code == "invalid_params"
        assert (
            client.call("workflow_status", {"run_id": RUN_ID})["pending_question"]
            == question
        )
        answered = client.call(
            "workflow_answer",
            {
                "run_id": RUN_ID,
                "request_id": question["request_id"],
                "answer": {"value": 29},
            },
        )
        assert answered["handle"] == started["handle"]
        # The answered coroutine returns; terminal wait observes owner delivery.
        qt_until(
            lambda: not controller.workflow_control().tabs()[0].busy,
            label="MCP answer delivery",
        )
        assert (
            client.call("wait", {"op": started["handle"], "timeout": 0})["status"]
            == "finished"
        )
        assert author.deliveries[0][0] == Decision(value=29)
        assert (
            client.call("workflow_status", {"run_id": RUN_ID})["pending_question"]
            is None
        )
    finally:
        client.context.session.close()


@pytest.fixture(params=[False, True], ids=["rpc", "mcp"])
def workflow_start_call(workflow_rpc, tmp_path, request):
    _, rpc = workflow_rpc

    def respond(method, params):
        reply = rpc.call(method, params)
        if not reply["ok"]:
            error = reply["error"]
            raise RemoteError(
                error["code"],
                error["message"],
                reason=error.get("reason"),
                data=error.get("data"),
            )
        return reply["result"]

    client = make_client(tmp_path, respond) if request.param else None
    call = respond if client is None else client.call
    method = "workflow.start" if client is None else "workflow_start"
    try:
        yield lambda params: call(method, params)
    finally:
        if client is not None:
            client.context.session.close()


@pytest.mark.parametrize(
    "run_id",
    [
        "q1-parity-51-20261025",
        RUN_ID.upper(),
        RUN_ID[:-1],
        RUN_ID + "0",
        "g" * 32,
        RUN_ID + "-000000-1",
        RUN_ID + "\n",
    ],
    ids=[
        "label",
        "uppercase",
        "short",
        "long",
        "nonhex",
        "operation",
        "newline",
    ],
)
def test_invalid_run_id_is_input_error_without_operation(
    workflow_rpc, workflow_start_call, run_id
):
    _, rpc = workflow_rpc
    tab = result(rpc, "workflow.open", name="synthetic")["tab_id"]
    before = result(rpc, "workflow.status")
    operations = result(rpc, "operation.active")
    with pytest.raises((RemoteError, GuiRpcError)) as rejected:
        workflow_start_call({"tab_id": tab, "run_id": run_id})
    assert rejected.value.code == "invalid_params"
    assert "run_id" in str(rejected.value)
    assert "32 lowercase hexadecimal characters" in str(rejected.value)
    assert "[0-9a-f]{32}" in str(rejected.value)
    assert result(rpc, "operation.active") == operations == {"operations": []}
    assert result(rpc, "workflow.status") == before


def test_empty_run_id_keeps_nonempty_admission_error(workflow_rpc, workflow_start_call):
    _, rpc = workflow_rpc
    tab = result(rpc, "workflow.open", name="synthetic")["tab_id"]
    with pytest.raises((RemoteError, GuiRpcError)) as rejected:
        workflow_start_call({"tab_id": tab, "run_id": ""})
    assert rejected.value.code == "invalid_params"
    assert "'run_id' must be non-empty" in str(rejected.value)
    assert result(rpc, "operation.active") == {"operations": []}


def test_workflow_scoped_cancel_uses_native_host_and_preserves_stop(workflow_rpc):
    controller, rpc = workflow_rpc
    facet = controller.workflow_control()
    facet.configure((AskAuthor().attachment(),))
    tab = result(rpc, "workflow.open", name="asking")["tab_id"]
    result(rpc, "workflow.start", tab_id=tab, run_id=RUN_ID)
    qt_until(
        lambda: facet.pending_question(RUN_ID) is not None,
        label="native Ask for scoped control",
    )
    rejected = result(
        rpc, "workflow.cancel", run_id=RUN_ID, scope="workflow", expected=1
    )
    assert rejected["accepted"] is False
    assert rejected["reason"] == "sequence mismatch"
    status = result(rpc, "workflow.status", run_id=RUN_ID)
    assert status["status"]["live_paths"] == ["workflow:asking"]
    accepted = result(rpc, "workflow.cancel", run_id=RUN_ID, scope="workflow:asking")
    assert accepted["accepted"] is True
    result(rpc, "workflow.stop", run_id=RUN_ID)
    qt_until(lambda: not facet.tabs()[0].busy, label="script Stop terminal delivery")
    assert (
        result(rpc, "workflow.status", run_id=RUN_ID)["status"]["lifecycle"]
        == "cancelled"
    )


@pytest.mark.parametrize("selector", [{}, {"scope": "workflow:asking"}])
def test_root_cancel_stops_the_workflow_and_keeps_its_question(
    workflow_rpc, tmp_path, selector
):
    controller, rpc = workflow_rpc
    facet = controller.workflow_control()
    facet.configure((AskAuthor().attachment(),))
    client = make_client(tmp_path, lambda method, params: result(rpc, method, **params))
    try:
        tab = client.call("workflow_open", {"name": "asking"})["tab_id"]
        client.call("workflow_start", {"tab_id": tab, "run_id": RUN_ID})
        qt_until(
            lambda: facet.pending_question(RUN_ID) is not None,
            label="native Ask before root cancel",
        )
        question = client.call("workflow_status", {"run_id": RUN_ID})[
            "pending_question"
        ]
        assert client.call("cancel", {"run_id": RUN_ID, **selector})["accepted"] is True
        qt_until(lambda: not facet.tabs()[0].busy, label="root cancel delivery")
        stopped = client.call("workflow_status", {"run_id": RUN_ID})
        assert stopped["status"]["lifecycle"] == "cancelled"
        assert stopped["last_exchange"] == {
            "question": question,
            "answer": None,
            "state": "cancelled",
        }
    finally:
        client.context.session.close()


def test_answer_is_required_but_explicit_null_reaches_the_answer_schema(workflow_rpc):
    controller, rpc = workflow_rpc
    facet = controller.workflow_control()
    facet.configure((AskAuthor().attachment(),))
    tab = result(rpc, "workflow.open", name="asking")["tab_id"]
    result(rpc, "workflow.start", tab_id=tab, run_id=RUN_ID)
    qt_until(
        lambda: facet.pending_question(RUN_ID) is not None,
        label="native Ask for answer admission",
    )
    question = result(rpc, "workflow.status", run_id=RUN_ID)["pending_question"]
    target = {"run_id": RUN_ID, "request_id": question["request_id"]}

    with pytest.raises(RemoteError, match="missing 'answer'") as missing:
        rpc.call("workflow.answer", target)
    assert missing.value.code == "invalid_params"
    null = rpc.call("workflow.answer", {**target, "answer": None})["error"]
    assert (null["code"], null["reason"]) == ("invalid_params", "answer_validation")
    status = result(rpc, "workflow.status", run_id=RUN_ID)
    assert status["pending_question"] == question


def test_mcp_status_retains_accepted_exchange_after_answer(workflow_rpc, tmp_path):
    controller, rpc = workflow_rpc
    control = controller.workflow_control()
    control.configure((AskAuthor().attachment(),))
    client = make_client(tmp_path, lambda method, params: result(rpc, method, **params))
    try:
        opened = client.call("workflow_open", {"name": "asking"})
        assert client.call("workflow_status", {})["tabs"] == [opened]
        tab = opened["tab_id"]
        client.call("workflow_start", {"tab_id": tab, "run_id": RUN_ID})
        # The retained invocation must publish its answerable Ask on-owner.
        qt_until(
            lambda: control.pending_question(RUN_ID) is not None,
            label="exchange Ask",
        )
        waiting = client.call("workflow_status", {"run_id": RUN_ID})
        question = waiting["pending_question"]
        assert waiting["last_exchange"] is None
        client.call(
            "workflow_answer",
            {
                "run_id": RUN_ID,
                "request_id": question["request_id"],
                "answer": {"value": 31},
            },
        )
        # The answered coroutine must reach terminal owner delivery.
        qt_until(lambda: not control.tabs()[0].busy, label="exchange answer delivery")
        status = client.call("workflow_status", {"run_id": RUN_ID})
        assert status.get("last_exchange") == {
            "question": question,
            "answer": {"value": 31},
            "state": "answered",
        }
        assert status["pending_question"] is None
    finally:
        client.context.session.close()


def test_mcp_operation_projection_replaces_the_whole_set(workflow_rpc, tmp_path):
    controller, rpc = workflow_rpc
    control = controller.workflow_control()
    control.configure((plot_attachment(),))
    client = make_client(tmp_path, lambda method, params: result(rpc, method, **params))
    try:
        tab = client.call("workflow_open", {"name": "operation-plots"})["tab_id"]
        client.call("workflow_start", {"tab_id": tab, "run_id": RUN_ID})
        for stage, expected in (
            (1, ["trend", "operation/measurement", "operation/diagnostic"]),
            (2, ["trend", "operation/measurement"]),
        ):
            qt_until(
                lambda: (
                    control.pending_question(RUN_ID) is not None
                    or not control.tabs()[0].busy
                ),
                label=f"operation {stage} question or terminal delivery",
            )
            status = client.call("workflow_status", {"run_id": RUN_ID})
            assert status["pending_question"] is not None, status
            assert status["pending_question"]["question"]["point"] == stage
            assert (
                client.call("workflow_figures", {"run_id": RUN_ID})["names"] == expected
            )
            for name in expected:
                reply = client.call("workflow_figure", {"run_id": RUN_ID, "name": name})
                assert reply.images[0].data.startswith(b"\x89PNG\r\n\x1a\n")
            client.call(
                "workflow_answer",
                {
                    "run_id": RUN_ID,
                    "request_id": status["pending_question"]["request_id"],
                    "answer": {"value": stage},
                },
            )
            qt_until(
                lambda stage=stage: (
                    (question := control.pending_question(RUN_ID)) is None
                    or question["question"]["point"] != stage
                ),
                label=f"operation {stage} answer consumed",
            )
        qt_until(lambda: not control.tabs()[0].busy, label="plot terminal delivery")
        assert client.call("workflow_figures", {"run_id": RUN_ID})["names"] == [
            "trend",
            "operation/measurement",
        ]
        assert client.call("workflow_close", {"tab_id": tab})["closed"]
    finally:
        client.context.session.close()


def test_workflow_tabs_keep_independent_shared_drafts(workflow_rpc):
    _, rpc = workflow_rpc
    first = result(rpc, "workflow.open", name="synthetic")["tab_id"]
    second = result(rpc, "workflow.open", name="synthetic")["tab_id"]
    target = {"kind": "workflow", "tab_id": first, "form": "plan"}
    assert result(
        rpc, "draft.edit", target=target, ops=[{"path": ["value"], "value": 7}]
    ) == {"changed": True, "errors": []}
    assert result(rpc, "draft.read", target=target) == {
        "path": [],
        "input": {"value": 7},
        "values": [{"path": ["value"], "value": 7}],
        "errors": [],
    }
    field = result(rpc, "draft.describe", target=target, path=["value"])
    assert field["input_present"] is True
    assert field["input"] == field["value"] == 7
    assert field["target"]["kind"] == "integer"
    assert result(rpc, "draft.read", target={**target, "tab_id": second})["input"] == {
        "value": 3
    }
    assert len(result(rpc, "workflow.status")["tabs"]) == 2
    assert result(rpc, "workflow.close", tab_id=first) == {
        "tab_id": first,
        "closed": True,
    }
    assert result(rpc, "workflow.status")["tabs"][0]["tab_id"] == second


def test_workflow_start_runs_the_draft_and_keeps_terminal_data(workflow_rpc):
    controller, rpc = workflow_rpc
    tab = result(rpc, "workflow.open", name="synthetic")["tab_id"]
    result(
        rpc,
        "draft.edit",
        target={"kind": "workflow", "tab_id": tab, "form": "tunables"},
        ops=[{"path": ["value"], "value": 9}],
    )
    receipt = result(rpc, "workflow.start", tab_id=tab, run_id=RUN_ID)
    assert receipt["run_id"] == RUN_ID
    assert receipt["operation_id"] > 0
    assert not result(rpc, "workflow.close", tab_id=tab)["closed"]
    # Submitted worker and queued delivery must settle; the timer is only a watchdog.
    qt_until(
        lambda: not controller.workflow_control().tabs()[0].busy,
        label="workflow terminal delivery",
    )
    status = result(rpc, "workflow.status", run_id=RUN_ID)
    assert status["tab_id"] == tab
    assert status["status"]["lifecycle"] == "done"
    records = result(rpc, "workflow.records", run_id=RUN_ID)["records"]
    assert records[0]["encoded_record"]["value"] == {"value": 9}
    operation = records[0]["operations"][0]
    assert (operation["kind"], operation["iteration"], operation["attempt"]) == (
        "wait_until",
        0,
        1,
    )
    assert operation["stopped"] is False
    assert operation["outcome"] == "completed"
    assert operation["reason"] is None
    native = controller.workflow_control().records(RUN_ID)[0].operations[0]
    assert operation["started_at"] == native.started_at.isoformat()
    assert operation["finished_at"] == native.finished_at.isoformat()
    assert result(rpc, "workflow.records", run_id=RUN_ID, since=1)["records"] == []
    assert result(rpc, "workflow.figures", run_id=RUN_ID)["names"] == ["trend"]
    png = result(rpc, "workflow.figure", run_id=RUN_ID, name="trend")
    assert png_size(base64.b64decode(png["png_b64"])) == reading_png_size()


def test_workflow_busy_plan_is_locked_but_tunables_edit_and_apply_are_separate(
    workflow_rpc,
):
    controller, rpc = workflow_rpc
    controller.workflow_control().configure((AskAuthor().attachment(),))
    tab = result(rpc, "workflow.open", name="asking")["tab_id"]
    plan = {"kind": "workflow", "tab_id": tab, "form": "plan"}
    knobs = {**plan, "form": "tunables"}
    result(rpc, "workflow.start", tab_id=tab, run_id=RUN_ID)
    qt_until(
        lambda: (
            result(rpc, "workflow.status", run_id=RUN_ID)["pending_question"]
            is not None
        ),
        label="waiting workflow permits tunables Apply",
    )
    rejected = rpc.call(
        "draft.edit", {"target": plan, "ops": [{"path": ["value"], "value": 7}]}
    )["error"]
    assert rejected["code"] == "controller_error"
    assert "locked" in rejected["message"] and "ops[" not in rejected["message"]
    assert result(rpc, "draft.read", target=plan)["input"] == {"value": 3}

    result(rpc, "draft.edit", target=knobs, ops=[{"path": ["value"], "value": 9}])
    applied = result(rpc, "workflow.tunables", run_id=RUN_ID, batch=[])
    assert applied["revision"] == 1 and applied["values"] == {"value": 9}
    batch = [{"path": ["value"], "value": 11}, {"path": ["value"], "value": 13}]
    applied = result(rpc, "workflow.tunables", run_id=RUN_ID, batch=batch)
    assert applied["revision"] == 2 and applied["values"] == {"value": 13}
    refused = [{"path": ["value"], "value": 15}, {"path": ["missing"], "value": 1}]
    rejected = rpc.call("workflow.tunables", {"run_id": RUN_ID, "batch": refused})
    assert rejected["error"]["data"]["edit_index"] == 1
    assert result(rpc, "draft.read", target=knobs)["input"] == {"value": 15}
    applied = result(rpc, "workflow.tunables", run_id=RUN_ID, batch=[])
    assert applied["revision"] == 3 and applied["values"] == {"value": 15}


def test_workflow_invalid_path_and_stale_run_keep_native_errors(workflow_rpc):
    _, rpc = workflow_rpc
    tab = result(rpc, "workflow.open", name="synthetic")["tab_id"]
    bad_path = rpc.call(
        "draft.describe",
        {
            "target": {"kind": "workflow", "tab_id": tab, "form": "plan"},
            "path": ["unknown"],
        },
    )
    assert bad_path["error"]["reason"] == "form_path"
    assert bad_path["error"]["data"]["form_path"] == ["unknown"]
    stale = rpc.call("workflow.stop", {"run_id": "stale"})
    assert stale["error"]["code"] == "precondition_failed"
    assert stale["error"]["reason"] == "run_mismatch"


def test_workflow_observer_can_read_but_cannot_edit_draft(workflow_rpc):
    _, rpc = workflow_rpc
    tab = result(rpc, "workflow.open", name="synthetic")["tab_id"]
    target = {"kind": "workflow", "tab_id": tab, "form": "plan"}
    result(rpc, "control.release")
    rpc.remote.on_client_close(rpc.link, on_owner_thread=True)
    rpc.link = ClientLink("observer", token_required=False)
    rpc.remote.on_client_open(rpc.link)
    result(rpc, "control.connect", label="observer", mode="readonly")
    assert result(rpc, "draft.read", target=target)["input"] == {"value": 3}
    assert result(rpc, "draft.describe", target=target, path=["value"])["value"] == 3
    rejected = rpc.call("draft.edit", {"target": target, "ops": []})
    assert rejected["error"]["reason"] == "not_holder"
