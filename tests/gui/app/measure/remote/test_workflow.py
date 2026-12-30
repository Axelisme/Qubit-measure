"""Workflow commands over RPC, and one whole run through the MCP tools."""

import base64
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import create_model
from zcu_tools.cfg_model import ConstWaveformCfg, PulseSpec
from zcu_tools.experiment.workflows import Live, WorkflowEnv, workflow
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.form import FormEnv, FormPath, InputConverter, Option
from zcu_tools.gui.form_adapter import ModuleInputField
from zcu_tools.gui.remote.errors import RemoteError

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._context_reads import capture_focus
from tests.gui._png import png_size, reading_png_size
from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._offline_app import offline_controller
from tests.gui.app.measure._operation_plots import attachment as operation_plots
from tests.gui.app.measure._workflow_ask import (
    Native,
    Values,
    asking,
    prepare_session,
    registration,
)
from tests.gui.app.measure.remote._helpers import make_view
from tests.mcp.measure._support import make_client
from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry

from ._form_rpc import FormRpc, ImmediateScheduler


@workflow("quick", "Plot, wait once and commit both drafts")
async def quick(env: WorkflowEnv[None], plan: Native, tun: Live[Native]) -> None:
    figure, axes = env.plots.subplots(num="trend")
    axes.plot([0, 1], [plan.value, tun.current.value])
    figure.show()
    await env.wait_until(env.started_at)
    env.commit(Native(value=100 * plan.value + tun.current.value))


class WorkflowRpc(FormRpc):
    """A controlling client of an app that offers quick, asking and operation-plots."""

    def __init__(self, controller: Controller) -> None:
        self.controller = controller
        remote = RemoteControlAdapter(
            controller,
            ControlOptions(port=0),
            ImmediateScheduler(),
            render_view=make_view(),
        )
        super().__init__(remote)

    def open(self, name: str) -> str:
        return self.result("workflow.open", name=name)["tab_id"]

    def status(self, run_id: str) -> dict[str, Any]:
        return self.result("workflow.status", run_id=run_id)

    def ask(self) -> dict[str, Any]:
        """Start an asking run; return its start receipt plus the open question."""
        receipt = self.result("workflow.start", tab_id=self.open("asking"))
        return {**receipt, "question": self.wait_question(receipt["run_id"])}

    def wait_question(self, run_id: str, point: int = 1) -> dict[str, Any]:
        def asked() -> bool:
            question = self.status(run_id)["pending_question"]
            return question is not None and question["question"]["point"] == point

        qt_until(asked, label=f"question {point}")
        return self.status(run_id)["pending_question"]

    def wait_idle(self, run_id: str) -> dict[str, Any]:
        qt_until(lambda: not self.status(run_id)["busy"], label="workflow delivery")
        return self.status(run_id)

    def refusal(self, method: str, **params: object) -> tuple[str, str | None, Any]:
        with pytest.raises(RemoteError) as refused:
            self.result(method, **params)
        return refused.value.code, refused.value.reason, refused.value.data


@pytest.fixture
def rpc(qapp, tmp_path: Path) -> Iterator[WorkflowRpc]:
    controller = offline_controller(tmp_path)
    prepare_session(controller.session_services, tmp_path)
    control = controller.workflow_control()
    control.configure((registration(quick), asking(), operation_plots()))
    client = WorkflowRpc(controller)
    yield client
    for tab in control.tabs():
        if tab.busy and tab.run_id is not None:
            control.stop(tab.run_id)
    controller.close()
    for tab in control.tabs():
        control.close(tab.tab_id)
    client.remote.on_client_close(client.link, on_owner_thread=True)
    qapp.processEvents()


def _draft(tab: str, form: str = "plan") -> dict[str, str]:
    return {"kind": "workflow", "tab_id": tab, "form": form}


def _set(value: object, *path: str) -> dict[str, object]:
    return {"path": list(path or ("value",)), "value": value}


def test_a_client_edits_starts_reads_and_closes_a_workflow(rpc: WorkflowRpc) -> None:
    assert rpc.refusal("workflow.open", name="gone")[0] == "invalid_params"
    tab, other = rpc.open("quick"), rpc.open("quick")
    catalog = rpc.result("workflow.status")
    assert catalog["names"] == ["quick", "asking", "operation-plots"]
    assert [item["tab_id"] for item in catalog["tabs"]] == [tab, other]
    edited = rpc.result("draft.edit", target=_draft(tab), ops=[_set(7)])
    assert edited == {"changed": True, "errors": []}
    rpc.result("draft.edit", target=_draft(tab, "tunables"), ops=[_set(9)])
    assert rpc.result("draft.read", target=_draft(tab)) == {
        "path": [],
        "input": {"value": 7},
        "values": [{"path": ["value"], "value": 7}],
        "errors": [],
    }
    described = rpc.result("draft.describe", target=_draft(tab), path=["value"])
    assert (described["value"], described["target"]["kind"]) == (7, "integer")
    assert rpc.result("draft.read", target=_draft(other))["input"] == {"value": 1}

    receipt = rpc.result("workflow.start", tab_id=tab)
    run_id = receipt["run_id"]
    assert receipt == {
        "tab_id": tab,
        "run_id": run_id,
        "operation_id": receipt["operation_id"],
    }
    assert not rpc.result("workflow.close", tab_id=tab)["closed"]
    status = rpc.wait_idle(run_id)
    assert (status["tab_id"], status["status"]["lifecycle"]) == (tab, "done")
    assert status["status"]["committed_seq"] == 1

    (record,) = rpc.result("workflow.records", run_id=run_id)["records"]
    (native,) = rpc.controller.workflow_control().records(run_id)
    assert record["encoded_record"]["value"] == {"value": 709}
    assert (record["commit_seq"], record["revisions"]) == (1, [0])
    (operation,) = native.operations
    assert record["operations"] == [
        {
            "kind": "wait_until",
            "iteration": 0,
            "attempt": 1,
            "started_at": operation.started_at.isoformat(),
            "finished_at": operation.finished_at.isoformat(),
            "outcome": "completed",
            "reason": None,
            "stopped": False,
            "name": operation.name,
        }
    ]
    assert rpc.result("workflow.records", run_id=run_id, since=1)["records"] == []
    records_before_zero = rpc.refusal("workflow.records", run_id=run_id, since=-1)
    assert records_before_zero[0] == "invalid_params"
    assert rpc.result("workflow.figures", run_id=run_id)["names"] == ["trend"]
    png = rpc.result("workflow.figure", run_id=run_id, name="trend")["png_b64"]
    assert png_size(base64.b64decode(png)) == reading_png_size()
    unknown = rpc.refusal("workflow.figure", run_id=run_id, name="gone")
    assert unknown[:2] == ("invalid_params", "unknown_figure")

    assert rpc.result("workflow.close", tab_id=tab) == {"tab_id": tab, "closed": True}
    stale = rpc.refusal("workflow.stop", run_id=run_id)
    assert stale[:2] == ("precondition_failed", "run_mismatch")


def test_a_running_plan_is_locked_and_tunables_apply_in_revisions(
    rpc: WorkflowRpc,
) -> None:
    run = rpc.ask()
    knobs = _draft(run["tab_id"], "tunables")
    with pytest.raises(RemoteError, match="locked") as locked:
        rpc.result("draft.edit", target=_draft(run["tab_id"]), ops=[_set(7)])
    assert locked.value.code == "controller_error"
    assert rpc.result("draft.read", target=_draft(run["tab_id"]))["input"] == {
        "value": 1
    }

    def apply(*batch: dict[str, object]) -> tuple[int, dict[str, int]]:
        params = {"run_id": run["run_id"], "batch": list(batch)}
        reply = rpc.result("workflow.tunables", **params)
        return reply["revision"], reply["values"]

    rpc.result("draft.edit", target=knobs, ops=[_set(9)])
    assert rpc.status(run["run_id"])["status"]["revision"] == 0
    assert apply() == (1, {"value": 9})
    assert apply(_set(11), _set(13)) == (2, {"value": 13})
    batch = [_set(15), _set(1, "missing")]
    refused = rpc.refusal("workflow.tunables", run_id=run["run_id"], batch=batch)
    assert refused[2]["edit_index"] == 1
    assert rpc.result("draft.read", target=knobs)["input"] == {"value": 15}
    assert apply() == (3, {"value": 15})


def test_a_waiting_workflow_blocks_shutdown_and_cancels_by_its_handle(
    rpc: WorkflowRpc,
) -> None:
    run = rpc.ask()
    token = run["operation_id"]
    for discard in (False, True):
        refused = rpc.refusal("app.shutdown", discard_unsaved=discard)
        assert refused[1] == "busy"
    (operation,) = rpc.result("operation.active")["operations"]
    assert operation.pop("elapsed_s") >= 0
    assert "asking" in operation.pop("doing")
    assert operation == {
        "op": token,
        "tab": run["tab_id"],
        "kind": "workflow",
        "by": "agent",
    }
    cancelled = rpc.result("operation.cancel", operation_id=token)
    assert cancelled == {"status": "cancelling"}
    rpc.wait_idle(run["run_id"])
    assert rpc.result("operation.await", operation_id=token) == {
        "reason": "completed",
        "status": "cancelled",
    }
    assert rpc.result("operation.active") == {"operations": []}


@pytest.mark.parametrize("selector", [{}, {"scope": "workflow:asking"}])
def test_cancelling_the_root_stops_the_run_and_keeps_its_question(
    rpc: WorkflowRpc, selector
) -> None:
    run = rpc.ask()
    run_id = run["run_id"]
    assert rpc.status(run_id)["status"]["live_paths"] == ["workflow:asking"]
    mismatched = rpc.result("workflow.cancel", run_id=run_id, expected=1, **selector)
    assert (mismatched["accepted"], mismatched["reason"]) == (
        False,
        "sequence mismatch",
    )
    assert rpc.status(run_id)["status"]["lifecycle"] == "waiting"
    assert rpc.result("workflow.cancel", run_id=run_id, **selector)["accepted"] is True
    stopped = rpc.wait_idle(run_id)
    assert stopped["status"]["lifecycle"] == "cancelled"
    assert stopped["last_exchange"] == {
        "question": run["question"],
        "answer": None,
        "state": "cancelled",
    }


def test_an_answer_must_match_the_question_and_its_schema(rpc: WorkflowRpc) -> None:
    run = rpc.ask()
    question, request_id = run["question"], run["question"]["request_id"]
    assert question["question_type"] == "Choose"
    assert question["question"] == {"question_type": "authored evidence", "point": 1}
    assert question["answer_schema"]["properties"]["value"]["type"] == "integer"
    waiting = rpc.status(run["run_id"])
    assert waiting["last_exchange"] is None

    def refusal(**params: object) -> tuple[str, str | None, Any]:
        return rpc.refusal("workflow.answer", run_id=run["run_id"], **params)

    assert refusal(request_id=request_id)[0] == "invalid_params"
    assert refusal(answer={"value": 4})[0] == "invalid_params"
    for answer in (None, {"value": "bad"}):
        code, reason, _ = refusal(request_id=request_id, answer=answer)
        assert (code, reason) == ("invalid_params", "answer_validation")
    # The ID is checked first, so a stale client learns which question is open.
    assert refusal(request_id="old", answer={"value": "bad"}) == (
        "precondition_failed",
        "question_mismatch",
        {"pending_request_id": request_id},
    )
    assert rpc.status(run["run_id"]) == waiting

    accepted = rpc.result(
        "workflow.answer",
        run_id=run["run_id"],
        request_id=request_id,
        answer={"value": 4},
    )
    assert accepted["operation_id"] == run["operation_id"]
    rpc.wait_idle(run["run_id"])
    _, reason, data = refusal(request_id=request_id, answer={"value": 5})
    assert (reason, data) == ("question_mismatch", {"pending_request_id": None})


def test_mcp_runs_a_workflow_from_open_to_its_last_answer(
    rpc: WorkflowRpc, tmp_path: Path
) -> None:
    client = make_client(tmp_path, lambda method, params: rpc.result(method, **params))
    try:
        tab = client.call("workflow_open", {"name": "operation-plots"})["tab_id"]
        started = client.call("workflow_start", {"tab_id": tab})
        run = {"run_id": started["run_id"]}
        for stage, names in (
            (1, ["trend", "operation/measurement", "operation/diagnostic"]),
            (2, ["trend", "operation/measurement"]),
        ):
            rpc.wait_question(run["run_id"], stage)
            question = client.call("workflow_status", run)["pending_question"]
            assert client.call("workflow_figures", run)["names"] == names
            answer = {"request_id": question["request_id"], "answer": {"value": stage}}
            replied = client.call("workflow_answer", {**run, **answer})
            assert replied["handle"] == started["handle"]
        image = client.call("workflow_figure", {**run, "name": names[-1]}).images[0]
        assert image.data.startswith(b"\x89PNG\r\n\x1a\n")
        rpc.wait_idle(run["run_id"])
        waited = client.call("wait", {"op": started["handle"], "timeout": 0})
        assert waited["status"] == "finished"
        status = client.call("workflow_status", run)
        assert status["last_exchange"] == {
            "question": question,
            "answer": {"value": 2},
            "state": "answered",
        }
        assert status["pending_question"] is None
        records = client.call("workflow_records", run)["records"]
        assert [record["encoded_record"]["value"] for record in records] == [
            {"value": 1},
            {"value": 2},
        ]
        assert client.call("workflow_figures", run)["names"] == names
        assert client.call("workflow_close", {"tab_id": tab})["closed"]
    finally:
        client.context.session.close()


@pytest.mark.parametrize("method", ["workflow.refresh_sources", "workflow.reset_cfg"])
def test_a_running_workflow_refuses_to_replace_any_draft(
    rpc: WorkflowRpc, method: str
) -> None:
    rpc.controller.session_services.device.register_device("bias", SnapshotDevice())
    idle, running = rpc.open("asking"), rpc.ask()["tab_id"]
    for tab, reason in ((running, "invalid_run_state"), (idle, "device_busy")):
        knobs = _draft(tab, "tunables")
        rpc.result("draft.edit", target=knobs, ops=[_set(7)])
        assert rpc.refusal(method, tab_id=tab)[:2] == ("precondition_failed", reason)
        assert rpc.result("draft.read", target=knobs)["input"] == {"value": 7}
    assert rpc.refusal(method, tab_id="missing")[0] == "invalid_params"


@pytest.fixture
def pulse(rpc: WorkflowRpc) -> Iterator[tuple[str, Callable[[float], None]]]:
    """A tab whose forms choose a Library pulse; the function sets that frequency."""
    field = ModuleInputField(PulseSpec, nullable=True)

    class PulseValues(Values):
        @classmethod
        def options(cls, env: FormEnv) -> Mapping[FormPath, tuple[Option, ...]]:
            return {("drive",): field.options(env)}

        @classmethod
        def converters(cls, env: FormEnv) -> Mapping[FormPath, InputConverter]:
            return {("drive",): field.converter(env)}

    model = create_model(
        "PulseValuesModel", __base__=PulseValues, drive=(field.annotation, None)
    )
    context = rpc.controller.context_control
    before = registry_state()
    try:
        register_fakes()
        context.add_component("Q1", "fake/drive/a", {}, point="source")
        target = capture_focus(context).target
        assert target is not None

        def set_pulse(freq: float) -> None:
            waveform = ConstWaveformCfg(length=0.1)
            spec = PulseSpec(ch=0, nqz=1, freq=freq, gain=0.2, waveform=waveform)
            context.set_module(target, "Q1.pi", spec)

        set_pulse(100)
        rpc.controller.workflow_control().configure(
            (registration(quick, plan_model=model, knobs_model=model),)
        )
        yield rpc.open("quick"), set_pulse
    finally:
        restore_registry(before)


_SELECT_PULSE = {"path": ["drive"], "select": "Q1.pi"}


def test_refresh_updates_a_selected_pulse_and_defaults_drop_it(
    rpc: WorkflowRpc, pulse
) -> None:
    tab, set_pulse = pulse
    plan, knobs = _draft(tab), _draft(tab, "tunables")
    rpc.result("draft.edit", target=plan, ops=[_SELECT_PULSE, _set("x")])
    rpc.result("draft.edit", target=knobs, ops=[_set(9)])
    set_pulse(200)

    def frequency() -> float:
        path = ["drive", "freq"]
        return rpc.result("draft.describe", target=plan, path=path)["value"]

    assert frequency() == 100
    refreshed = rpc.result("workflow.refresh_sources", tab_id=tab)
    assert frequency() == 200
    for form, target in (("plan", plan), ("tunables", knobs)):
        read = rpc.result("draft.read", target=target)
        assert read == {"path": [], **refreshed[form]}
    assert refreshed["plan"]["input"] == {"value": "x", "drive": "Q1.pi"}
    assert [row["path"] for row in refreshed["plan"]["errors"]] == [["value"]]
    assert refreshed["tunables"]["input"]["value"] == 9

    defaults = {
        "input": {"value": 1},
        "values": [{"path": ["value"], "value": 1}, {"path": ["drive"], "value": None}],
        "errors": [],
    }
    reset = rpc.result("workflow.reset_cfg", tab_id=tab)
    assert reset == {"plan": defaults, "tunables": defaults}


def test_pulse_edits_stop_at_the_refused_one_and_keep_those_before_it(
    rpc: WorkflowRpc, pulse
) -> None:
    plan, expr = _draft(pulse[0]), {"expr": "1 / 0"}
    inline = {"path": ["drive"], "command": "to_inline"}
    ops = [_SELECT_PULSE, inline, _set(expr, "drive", "gain")]
    for bad, index in ((_set(2, "drive", "unknown"), 3), (_set(None, "drive"), 0)):
        batch = [*ops, bad] if index else [bad]
        with pytest.raises(RemoteError, match=rf"ops\[{index}\]") as refused:
            rpc.result("draft.edit", target=plan, ops=batch)
        assert refused.value.code == "invalid_params"
        assert json.dumps(bad["path"]) in json.dumps(refused.value.data)
        kept = rpc.result("draft.read", target=plan)
        assert kept["input"]["drive"]["gain"] == expr
        assert [row["path"] for row in kept["errors"]] == [["drive", "gain"]]

    rpc.result("draft.edit", target=plan, ops=[_SELECT_PULSE])
    gain = rpc.result("draft.describe", target=plan, path=["drive", "gain"])
    assert gain["readonly"] and gain["source"]["selector_path"] == ["drive"]
