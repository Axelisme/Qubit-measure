"""Async recipe contracts through declarations and a recording GUI transport."""

from collections.abc import Callable
from pathlib import Path
from threading import Event, get_ident

import pytest
from pydantic import BaseModel, ValidationError
from zcu_tools.gui.form_adapter.sweep import LinRange
from zcu_tools.mcp.measure.recipe_api import KEEP, Expr, RecipeSession, recipe
from zcu_tools.mcp.measure.recipe_contracts import (
    MissingParameter,
    RecipeNeedsParameters,
)

from ._script_recipe_support import (
    Fit,
    Inputs,
    Report,
    SyntheticGui,
    start,
    wait_for_terminal,
)
from ._support import make_client


def test_async_declaration_runs_edits_analysis_and_single_synchronous_save(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()

    @recipe("synthetic", "Run and analyze a synthetic tab")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic", target={"qubit": "Q1"})
        tab.set("count", inputs.count)
        tab.set("kept", KEEP)
        tab.select("module", "captured-key")
        tab.command("module", "to_inline")
        run = await tab.run()
        assert run.run_id == "native-1"
        fit = await tab.analyze("primary", result=Fit)
        assert fit.result is not None
        assert fit.result.estimate == 3.5
        saved = tab.save()
        assert saved.run_id == run.run_id
        return Report(count=inputs.count)

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    try:
        assert synthetic.inputs.model_json_schema()["required"] == ["count"]
        execution = start(client, "synthetic")
        outcome = wait_for_terminal(execution).outcome
        assert outcome is not None
        assert outcome.status == "completed"
        assert outcome.report == Report(count=9)
        assert len(outcome.runs) == 1
        run = outcome.runs[0]
        assert (run.tab, run.adapter, run.run_id, run.status) == (
            "tab-1",
            "synthetic",
            "native-1",
            "completed",
        )
        assert len(run.saves) == 1
        assert {output.format for output in run.saves[0].outputs} == {"data_h5", "json"}
        methods = [name for name, _ in client.transport.sent]
        assert methods.index("tab.get_analyze_result") < methods.index(
            "tab.save_artifacts"
        )
        assert (
            next(
                params
                for method, params in client.transport.sent
                if method == "tab.save_artifacts"
            )["artifacts"]
            == "all"
        )
    finally:
        client.context.session.close()


@pytest.mark.parametrize("preflight", ["check_ready", "run"])
def test_cfg_preflight_lists_all_indexed_errors_without_starting_run(
    tmp_path: Path, preflight: str
) -> None:
    gui = SyntheticGui()
    errors = [
        {"path": ["tones", index, field], "message": "Field required"}
        for index in range(6)
        for field in ("start", "stop")
    ]

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        reply = gui.respond(method, params)
        if method in {"draft.read", "draft.describe"}:
            return {**reply, "errors": errors}
        return reply

    @recipe("synthetic", "Report all incomplete fields before acquisition")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        if preflight == "check_ready":
            tab.check_ready()
        await tab.run()
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        reply = client.run_recipe("synthetic", {"count": 9}).data
        assert reply["status"] == "needs_parameters"
        assert reply["missing"] == [
            f"tones[{index}].{field}"
            for index in range(6)
            for field in ("start", "stop")
        ]
        assert reply["parameter_errors"] == errors
        assert gui.runs == 0
    finally:
        client.context.session.close()


def test_run_cancel_delivers_partial_and_runs_cleanup_on_author_worker(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui(hold=True)
    threads: list[int] = []
    partial: list[bool] = []

    @recipe("synthetic", "Cancel a synthetic acquisition")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        threads.append(get_ident())
        tab = session.open_tab("synthetic")
        try:
            partial.append((await tab.run()).stop_requested)
            fit = await tab.analyze("primary", result=Fit)
            assert fit is not None
            return Report(count=inputs.count)
        finally:
            threads.append(get_ident())

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        assert gui.started.wait(3)
        execution.cancel(scope="run")
        snapshot = wait_for_terminal(execution)
        outcome = snapshot.outcome
        assert outcome is not None
        assert outcome.status == "completed"
        assert outcome.report == Report(count=9)
        assert partial == [True]
        assert len(outcome.runs) == 1
        assert all(run.stop_requested for run in outcome.runs)
        assert len(threads) == 2 and threads[0] == threads[1] != get_ident()
        assert snapshot.error is None
    finally:
        client.context.session.close()


def test_decorator_rejects_non_coroutine_and_invalid_report_annotations() -> None:
    def sync(session: RecipeSession, inputs: Inputs) -> Report:
        return Report(count=inputs.count)

    async def invalid(session: RecipeSession, inputs: Inputs) -> int:
        return inputs.count

    # This test deliberately sends invalid Python callables at the runtime boundary.
    def apply(decorate: Callable[..., object], function: object) -> object:
        return decorate(function)

    with pytest.raises(TypeError, match="coroutine"):
        apply(recipe("invalid", "Reject invalid authors"), sync)
    with pytest.raises(TypeError, match="Report"):
        apply(recipe("invalid", "Reject invalid authors"), invalid)


def test_invalid_inputs_fail_before_binding_gui(tmp_path: Path) -> None:
    @recipe("synthetic", "Validate input before connecting")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        return Report(count=inputs.count)

    client = make_client(tmp_path, recipes=(synthetic,))
    try:
        execution = client.context.session.recipes.start(
            client.context, client.recipe_path("synthetic"), {"count": "not an integer"}
        )
        assert wait_for_terminal(execution).status == "failed"
        assert client.transport.sent == []
    finally:
        client.context.session.close()


@pytest.mark.parametrize(
    "entry_name,point", [("entry", "point"), ("entry", None), (None, None)]
)
def test_writeback_question_validates_before_accept_and_save(
    tmp_path: Path, entry_name: str | None, point: str | None
) -> None:
    gui = SyntheticGui()

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        reply = gui.respond(method, params)
        if method == "tab.writeback_preview":
            reply["destination_context"] = {"entry_name": entry_name, "point": point}
        return reply

    @recipe("synthetic", "Ask before writing")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit)
        decision = await tab.ask_writeback()
        assert decision is not None
        if decision.accepted:
            receipt = tab.accept_writeback(decision.selections)
            assert receipt.status == "completed"
            assert receipt.items[0].destination.path == "Q1.freq"
            assert receipt.items[0].destination.entry_name == entry_name
            assert receipt.items[0].destination.point == point
        tab.save()
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.wait(3)
        assert execution.snapshot().error is None
        pending = execution.snapshot().pending_question
        assert pending is not None
        question = pending.question
        items = question.model_dump(mode="json")["proposal"]["items"]
        with pytest.raises((ValueError, ValidationError)):
            execution.answer_and_wait(
                {
                    "request_id": pending.request_id,
                    "answer": {
                        "accepted": True,
                        "selections": [{"id": "unknown"}],
                    },
                }
            )
        assert execution.snapshot().pending_question is not None
        reply = execution.answer_and_wait(
            {
                "request_id": pending.request_id,
                "answer": {
                    "accepted": True,
                    "selections": [{"id": item["id"]} for item in items],
                },
            }
        )
        assert reply.data["outcome"]["status"] == "completed"
        methods = [method for method, _ in client.transport.sent]
        assert methods.index("tab.writeback_accept") < methods.index(
            "tab.save_artifacts"
        )
    finally:
        client.context.session.close()


@pytest.mark.parametrize("summary", [{"estimate": 3.5}, None])
def test_analysis_summary_missing_authored_field_fails_without_repair(
    tmp_path: Path,
    summary: dict[str, float] | None,
) -> None:
    class RequiredFit(BaseModel):
        absent: float

    @recipe("synthetic", "Decode the exact owner summary")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=RequiredFit)
        return Report(count=inputs.count)

    gui = SyntheticGui()

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "tab.get_analyze_result":
            return {"summary": summary, "invalid": []}
        return gui.respond(method, params)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        snapshot = wait_for_terminal(execution)
        assert snapshot.status == "failed"
        assert snapshot.error is not None
        assert snapshot.error.type == "ValidationError"
        assert (
            "absent" in snapshot.error.message
            if summary is not None
            else "RequiredFit" in snapshot.error.message
        )
    finally:
        client.context.session.close()


def test_missing_parameters_is_terminal_and_releases_recipe_admission(
    tmp_path: Path,
) -> None:
    from zcu_tools.mcp.measure.recipe_contracts import (
        MissingParameter,
        RecipeNeedsParameters,
    )

    @recipe("missing", "Require an authored calibration parameter")
    async def missing(session: RecipeSession, inputs: Inputs) -> Report:
        raise RecipeNeedsParameters(
            (MissingParameter("frequency_mhz", "Provide the center frequency"),)
        )

    @recipe("next", "Prove the next recipe can be admitted")
    async def next_recipe(session: RecipeSession, inputs: Inputs) -> Report:
        return Report(count=inputs.count)

    client = make_client(tmp_path, recipes=(missing, next_recipe))
    try:
        execution = start(client, "missing")
        snapshot = wait_for_terminal(execution)
        assert snapshot.status == "needs_parameters"
        assert snapshot.missing == ("frequency_mhz",)
        assert snapshot.outcome is None
        following = start(client, "next")
        assert wait_for_terminal(following).status == "completed"
    finally:
        client.context.session.close()


def test_run_cancel_during_ask_is_acknowledged_noop(tmp_path: Path) -> None:
    @recipe("synthetic", "Keep the question pending when no Run is active")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit)
        answer = await tab.ask_writeback()
        assert answer is not None and answer.accepted
        return Report(count=inputs.count)

    client = make_client(tmp_path, SyntheticGui().respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.wait(3)
        pending = execution.snapshot().pending_question
        assert pending is not None
        reply = execution.cancel(scope="run")
        assert reply.data["cancelled"] is False
        assert reply.data["reason"] == "no run in progress"
        assert execution.snapshot().pending_question == pending
        answered = execution.answer_and_wait(
            {
                "request_id": pending.request_id,
                "answer": {"accepted": True, "selections": []},
            }
        )
        assert answered.data["outcome"]["status"] == "completed"
    finally:
        client.context.session.close()


def test_run_cancel_during_analysis_does_not_stop_analysis(tmp_path: Path) -> None:
    gui = SyntheticGui()
    analysis_started, release_analysis = Event(), Event()

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if (
            method == "operation.await"
            and params["operation_id"] == 100
            and not analysis_started.is_set()
        ):
            analysis_started.set()
            assert release_analysis.wait(3)
            return {"reason": "timeout"}
        return gui.respond(method, params)

    @recipe("synthetic", "Keep analysis running when cancelling only Run")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        fit = await tab.analyze("primary", result=Fit)
        assert fit.result is not None and fit.result.estimate == 3.5
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        assert analysis_started.wait(3)
        reply = execution.cancel(scope="run")
        release_analysis.set()
        assert reply.data["cancelled"] is False
        assert reply.data["reason"] == "no run in progress"
        assert wait_for_terminal(execution).status == "completed"
        assert not gui.cancelled.is_set()
    finally:
        release_analysis.set()
        client.context.session.close()


def test_interactive_analysis_hands_off_then_continues_after_owner_completion(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()
    finished = Event()

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "tab.analyze":
            return {"operation_id": 100, "interactive": True}
        if (
            method == "operation.await"
            and params["operation_id"] == 100
            and not finished.is_set()
        ):
            return {"reason": "timeout"}
        return gui.respond(method, params)

    @recipe("synthetic", "Wait for the GUI-owned interactive operation")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        fit = await tab.analyze("primary", result=Fit, interactive=True)
        assert fit.result is not None and fit.result.estimate == 3.5
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.wait(1)
        snapshot = execution.snapshot()
        assert snapshot.status == "interactive"
        handoff = snapshot.pending_analysis
        assert handoff is not None
        assert (handoff.tab, handoff.stage) == ("tab-1", "primary")
        assert handoff.op > 0
        finished.set()
        execution.join()
        assert execution.snapshot().status == "completed"
    finally:
        finished.set()
        client.context.session.close()


def test_save_transport_failure_does_not_claim_an_unreceived_report(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "tab.save_artifacts":
            raise OSError("Artifact transport failed")
        return gui.respond(method, params)

    @recipe("synthetic", "Report only confirmed owner Save receipts")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        tab.save()
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        snapshot = wait_for_terminal(execution)
        assert snapshot.status == "failed"
        outcome = snapshot.outcome
        assert outcome is not None
        saved = outcome.runs[0].saves
        assert saved == ()
    finally:
        client.context.session.close()


@pytest.mark.parametrize("value_kind", ["expression", "range"])
def test_form_writes_roundtrip_named_values_through_the_owner(
    tmp_path: Path, value_kind: str
) -> None:
    from ._recipe_support import LookbackGui

    path = ("rounds",) if value_kind == "expression" else ("sweep",)
    value = (
        Expr(text="2 + 3")
        if value_kind == "expression"
        else LinRange(start=10.0, stop=20.0, n=7)
    )
    expected = (
        5
        if value_kind == "expression"
        else {"kind": "linrange", "start": 10.0, "stop": 20.0, "n": 7}
    )

    @recipe("synthetic", "Roundtrip named Form values")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("lookback")
        tab.set(".".join(map(str, path)), value)
        observed = tab.read(".".join(map(str, path)))
        assert observed.value == expected
        assert observed.errors == ()
        return Report(count=inputs.count)

    gui = LookbackGui()
    client = make_client(tmp_path, gui, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.join()
        snapshot = execution.snapshot()
        assert snapshot.status == "completed", snapshot.error
        assert gui.owner.read_recipe_field(path).value == expected
    finally:
        client.context.session.close()


def test_form_reads_keep_structured_owner_values_for_selector_and_sweep_helpers(
    tmp_path: Path,
) -> None:
    from ._recipe_support import LookbackGui

    @recipe(
        "synthetic", "Read complete Form observations without guessing native models"
    )
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("lookback")
        sweep = tab.read("sweep")
        assert {"start", "stop", "n"}.issubset(sweep.fields)
        assert sweep.value == {"kind": "linrange", "start": 1.0, "stop": 2.0, "n": 51}
        module = tab.read("modules.readout")
        assert module.fields
        assert tab.read("rounds").value == 3
        tab.set("rounds", inputs.count)
        assert tab.read("rounds").value == inputs.count
        return Report(count=inputs.count)

    client = make_client(tmp_path, LookbackGui(), recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        outcome = wait_for_terminal(execution).outcome
        assert outcome is not None and outcome.status == "completed"
    finally:
        client.context.session.close()


def test_full_recipe_status_retains_run_conditions_analysis_and_writeback(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "draft.describe":
            assert params == {"target": {"kind": "tab", "tab_id": "tab-1"}, "path": []}
            return {
                "path": [],
                "target": None,
                "children": [],
                "input_present": True,
                "input": {"count": 9, "drive": "Q1.pulses.pi"},
                "value": {"count": 9},
                "value_status": "available",
                "errors": [],
                "selector": None,
                "source": None,
                "readonly": False,
            }
        if method == "tab.get_analyze_result":
            return {
                "summary": {"estimate": 3.5},
                "invalid": [{"path": "uncertainty", "reason": "unavailable"}],
            }
        return gui.respond(method, params)

    @recipe("synthetic", "Capture detail without implicit saving")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit)
        await tab.ask_writeback()
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.wait(3)
        before = list(client.transport.sent)
        full = client.call(
            "status", {"execution": execution.snapshot().execution, "detail": "full"}
        )
        detail = full.get("details")
        assert detail, (
            "Full status must retain owner conditions, analysis and candidates"
        )
        run = detail[0]
        assert (run["tab"], run["adapter"], run["run_id"]) == (
            "tab-1",
            "synthetic",
            "native-1",
        )
        assert run["conditions"]["value"] == {"count": 9}
        assert run["conditions"]["input"] == {"count": 9, "drive": "Q1.pulses.pi"}
        assert run["conditions"]["path"] == []
        assert run["conditions"]["target"] is None
        assert run["conditions"]["children"] == []
        assert run["analyses"][0]["summary"] == {"estimate": 3.5}
        assert run["analyses"][0]["invalid"] == [
            {"path": "uncertainty", "reason": "unavailable"}
        ]
        assert run["writeback"]["items"][0]["destination"]["path"] == "Q1.freq"
        assert client.transport.sent == before
        assert not any(method.startswith("tab.save") for method, _ in before)
    finally:
        client.context.session.close()


def test_recipe_full_preserves_native_estimate_uncertainty_and_operation_source(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()
    presentation = {
        "run_id": "native-1",
        "stage": "primary",
        "figure_names": ["fit_2"],
        "figures_replaced": True,
    }
    summary = {
        "estimate": 3.5,
        "stderr": 0.125,
        "unit": "native",
        "element": {"index": 2, "name": "Q3"},
    }

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "tab.get_analyze_result":
            return {
                "summary": summary,
                "presentation": presentation,
                "invalid": [{"path": "secondary", "reason": "non_finite"}],
            }
        return gui.respond(method, params)

    @recipe("synthetic", "Retain the analysis owner's native estimate facts")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit)
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.join()
        full = client.call(
            "status", {"execution": execution.snapshot().execution, "detail": "full"}
        )
        detail = full["details"][0]
        assert (detail["tab"], detail["run_id"], detail["op"]) == (
            "tab-1",
            "native-1",
            1,
        )
        analysis = detail["analyses"][0]
        assert (analysis["stage"], analysis["op"]) == ("primary", 2)
        assert analysis.get("presentation") == presentation
        assert analysis["summary"] == {
            "estimate": 3.5,
            "stderr": 0.125,
            "unit": "native",
            "element": {"index": 2, "name": "Q3"},
        }
        assert analysis["invalid"] == [{"path": "secondary", "reason": "non_finite"}]
        summary["estimate"] = 99
        assert (
            client.call("status", {"execution": full["execution"], "detail": "full"})[
                "details"
            ][0]["analyses"][0]["summary"]["estimate"]
            == 3.5
        )
    finally:
        client.context.session.close()


@pytest.mark.parametrize("answer_state", ["stale", "none"])
def test_mcp_rejected_answer_preserves_question_and_reports_pending_id(
    tmp_path: Path, answer_state: str
) -> None:
    @recipe("synthetic", "Confirm one request only")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit)
        answer = await tab.ask_writeback()
        assert answer is not None and answer.accepted
        return Report(count=inputs.count)

    client = make_client(tmp_path, SyntheticGui().respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.wait(3)
        pending = execution.snapshot().pending_question
        assert pending is not None
        key = execution.snapshot().execution
        if answer_state == "none":
            execution.answer_and_wait(
                {
                    "request_id": pending.request_id,
                    "answer": {"accepted": True, "selections": []},
                }
            )
        reply = client.call(
            "answer_and_wait",
            {
                "execution": key,
                "request_id": "old-id",
                "answer": {"accepted": True, "selections": []},
            },
        )
        assert reply.data == {
            "accepted": False,
            "reason": "No pending question for this request id",
            "pending_request_id": pending.request_id
            if answer_state == "stale"
            else None,
        }
        if answer_state == "stale":
            assert execution.snapshot().pending_question == pending
            answered = client.call(
                "answer_and_wait",
                {
                    "execution": key,
                    "request_id": pending.request_id,
                    "answer": {"accepted": True, "selections": []},
                },
            )
            assert answered.data == {
                **client.recipe_source("synthetic"),
                "execution": key,
                "status": "completed",
                "report": {"count": 9},
                "runs": [
                    {
                        "tab": "tab-1",
                        "adapter": "synthetic",
                        "run_id": "native-1",
                        "status": "completed",
                        "stop_requested": False,
                        "saves": [],
                        "save_errors": [],
                    }
                ],
            }
    finally:
        client.context.session.close()


def test_mcp_answer_requires_request_id_before_delivery(tmp_path: Path) -> None:
    @recipe("synthetic", "Keep malformed answers pending")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit)
        await tab.ask_writeback()
        return Report(count=inputs.count)

    client = make_client(tmp_path, SyntheticGui().respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.wait(3)
        with pytest.raises(ValueError, match="request_id"):
            client.call(
                "answer_and_wait",
                {
                    "execution": execution.snapshot().execution,
                    "answer": {"accepted": True, "selections": []},
                },
            )
        assert execution.snapshot().pending_question is not None
    finally:
        client.context.session.close()


def test_mcp_run_cancel_without_run_returns_noop_ack(tmp_path: Path) -> None:
    @recipe("synthetic", "Keep explicit question pending")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.ask_writeback()
        return Report(count=inputs.count)

    client = make_client(tmp_path, SyntheticGui().respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.wait(3)
        pending = execution.snapshot().pending_question
        reply = client.call(
            "cancel", {"execution": execution.snapshot().execution, "scope": "run"}
        )
        assert reply.data.get("cancelled") is False
        assert reply.data["reason"] == "no run in progress"
        assert execution.snapshot().pending_question == pending
    finally:
        client.context.session.close()


def test_mcp_missing_parameters_does_not_create_failed_outcome(tmp_path: Path) -> None:
    @recipe("synthetic", "Report missing authored input")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        raise RecipeNeedsParameters((MissingParameter("frequency", "Provide MHz"),))

    client = make_client(tmp_path, recipes=(synthetic,))
    try:
        reply = client.run_recipe("synthetic", {"count": 9})
        assert reply.data == {
            **client.recipe_source("synthetic"),
            "status": "needs_parameters",
            "execution": reply.data["execution"],
            "runs": [],
            "missing": ["frequency"],
            "outcome": None,
        }
        full = client.call(
            "status", {"execution": reply.data["execution"], "detail": "full"}
        )
        assert full["runs"] == []
    finally:
        client.context.session.close()


def test_mcp_interactive_wait_and_status_project_same_pending_owner(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()
    finished = Event()

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "tab.analyze":
            return {"operation_id": 100, "interactive": True}
        if (
            method == "operation.await"
            and params["operation_id"] == 100
            and not finished.is_set()
        ):
            return {"reason": "timeout"}
        return gui.respond(method, params)

    @recipe("synthetic", "Hand off the same GUI analysis operation")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit, interactive=True)
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        reply = client.run_recipe("synthetic", {"count": 9})
        key = reply.data["execution"]
        assert reply.data.get("pending") == {
            "tab": "tab-1",
            "stage": "primary",
            "op": 2,
        }
        assert reply.data["status"] == "interactive"
        assert client.call("status", {"execution": key}) == {
            **reply.data,
            "active_path": "recipe:synthetic/operation#2",
            "live_paths": ["recipe:synthetic/operation#2"],
        }
        assert client.call("wait", {"execution": key, "timeout": 1}).data == reply.data
        finished.set()
        client.context.session.recipes.get(key).join()
        assert client.call("status", {"execution": key}) == {
            **client.recipe_source("synthetic"),
            "execution": key,
            "status": "completed",
            "active_path": "recipe:synthetic",
            "live_paths": ["recipe:synthetic"],
            "report": {"count": 9},
            "runs": [
                {
                    "tab": "tab-1",
                    "adapter": "synthetic",
                    "run_id": "native-1",
                    "status": "completed",
                    "stop_requested": False,
                    "saves": [],
                    "save_errors": [],
                }
            ],
        }
    finally:
        finished.set()
        client.context.session.close()


def test_mapping_writeback_round_trips_without_guessing_or_mutating_owner_values(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui()
    proposed = {"pulse": {"gain": [0.2, None], "shape": "synthetic"}}

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "tab.writeback_preview":
            return {
                "has_draft": True,
                "items": [
                    {
                        "id": "param-0",
                        "kind": "module",
                        "target_name": "Q1.freq",
                        "actual_path": "library:opaque.key",
                        "proposed": proposed,
                    }
                ],
                "destination_context": {"entry_name": "entry", "point": "current"},
            }
        return gui.respond(method, params)

    @recipe("synthetic", "Confirm an opaque persistent module value")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        await tab.analyze("primary", result=Fit)
        answer = await tab.ask_writeback()
        assert answer is not None
        receipt = tab.accept_writeback(answer.selections)
        assert receipt.items[0].value == proposed
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.wait(3)
        pending = execution.snapshot().pending_question
        assert pending is not None
        items = pending.question.model_dump(mode="json")["proposal"]["items"]
        assert items[0]["value"] == proposed
        reply = execution.answer_and_wait(
            {
                "request_id": pending.request_id,
                "answer": {
                    "accepted": True,
                    "selections": [{"id": item["id"]} for item in items],
                },
            }
        )
        assert reply.data["outcome"]["status"] == "completed"
        assert proposed == {"pulse": {"gain": [0.2, None], "shape": "synthetic"}}
        writes = [
            params["stages"]
            for method, params in client.transport.sent
            if method == "tab.writeback_accept"
        ]
        assert writes == [[{"subtab_id": "analysis", "ids": ["param-0"]}]]
    finally:
        client.context.session.close()
