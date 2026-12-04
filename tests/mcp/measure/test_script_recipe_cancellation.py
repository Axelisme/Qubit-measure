"""Recipe cancellation at the public session/execution and MCP seams."""

import sys
from pathlib import Path
from threading import Event
from typing import Literal

import pytest
from zcu_tools.experiment import ScriptCancelled
from zcu_tools.mcp.measure.recipe_api import RecipeSession, recipe
from zcu_tools.mcp.measure.session import GuiRpcError

from ._script_recipe_support import (
    Fit,
    Inputs,
    Report,
    SyntheticGui,
    start,
)
from ._support import make_client


async def run_twice(
    session: RecipeSession, inputs: Inputs, partials: list[bool]
) -> Report:
    """Record two GUI Run completions using each test's own transport and list."""
    tab = session.open_tab("synthetic")
    partials.append((await tab.run()).stop_requested)
    partials.append((await tab.run()).stop_requested)
    return Report(count=inputs.count)


@pytest.mark.parametrize("scope", ["acquire", "schedule"])
def test_recipe_proxies_fine_scope_by_run_handle_and_projects_active_path(
    tmp_path: Path, scope: str
) -> None:
    gui = SyntheticGui(partial_first=True)
    waiting = Event()
    released = Event()
    requests: list[tuple[str, dict[str, object]]] = []
    partials: list[bool] = []
    path = "recipe:synthetic/operation#1/schedule#1/acquire#2"

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        requests.append((method, params))
        if method == "operation.status_scope":
            assert params == {"operation_id": 1}
            return {
                "active_path": "run/schedule#1/acquire#2",
                "live_paths": ["run/schedule#1/acquire#2"],
            }
        if method == "operation.cancel_scope":
            assert params["operation_id"] == 1
            expected = params.get("expected")
            accepted = expected is None or expected == (2 if scope == "acquire" else 1)
            if accepted:
                released.set()
            return {
                "cancelled": accepted,
                "reason": "scope cancellation requested"
                if accepted
                else "sequence mismatch",
                "active_path": "run/schedule#1/acquire#2",
            }
        if method == "operation.await" and params["operation_id"] == 1:
            waiting.set()
            return (
                {"reason": "completed", "status": "finished"}
                if released.is_set()
                else {"reason": "timeout"}
            )
        if method == "operation.cancel":
            released.set()
            return {"status": "requested"}
        return gui.respond(method, params)

    @recipe("synthetic", "Cancel a GUI-owned scope, then run again")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        return await run_twice(session, inputs, partials)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        assert waiting.wait(30), "The first GUI operation must enter its await"
        execution_id = execution.snapshot().execution
        assert client.call("status", {"execution": execution_id})["active_path"] == path
        rejected = client.call(
            "cancel", {"execution": execution_id, "scope": scope, "expected": 99}
        )
        assert rejected.data["cancelled"] is False
        assert rejected.data["reason"] == "sequence mismatch"
        assert rejected.data["active_path"] == path
        accepted = client.call("cancel", {"execution": execution_id, "scope": scope})
        assert accepted.data["cancelled"] is True
        assert accepted.data["active_path"] == path
        execution.join()
        assert execution.snapshot().status == "completed"
        assert partials == [True, False]
        assert [
            params["operation_id"]
            for method, params in requests
            if method == "operation.cancel_scope"
        ] == [1, 1]
        assert not [method for method, _ in requests if method == "operation.cancel"]
    finally:
        released.set()
        client.context.session.close()


@pytest.mark.parametrize("scope", ["acquire", "schedule"])
def test_fine_scope_old_recipe_op_cannot_cancel_the_next_run(
    tmp_path: Path, scope: str
) -> None:
    gui = SyntheticGui()
    waiting = Event()
    released = Event()
    scoped_requests: list[int] = []
    partials: list[bool] = []

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "operation.status_scope":
            assert params == {"operation_id": 2}
            return {
                "active_path": "run/schedule#1/acquire#1",
                "live_paths": ["run/schedule#1/acquire#1"],
            }
        if method == "operation.cancel_scope":
            assert params["operation_id"] == 2
            scoped_requests.append(2)
            gui.cancelled.set()
            released.set()
            return {
                "cancelled": True,
                "reason": "scope cancellation requested",
                "active_path": "run/schedule#1/acquire#1",
            }
        if method == "operation.await" and params["operation_id"] == 2:
            waiting.set()
            return (
                {"reason": "completed", "status": "finished"}
                if released.is_set()
                else {"reason": "timeout"}
            )
        return gui.respond(method, params)

    @recipe("synthetic", "Keep fine cancellation bound to the observed Run")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        return await run_twice(session, inputs, partials)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    execution = None
    try:
        execution = start(client, "synthetic")
        # The submitted two-Run author reaches this responder for operation 2.
        # Its arrival, not elapsed time, establishes which handle is active.
        assert waiting.wait(30), "The second Run must enter its await responder"
        first, second = execution.snapshot().details
        path = "recipe:synthetic/operation#2/schedule#1/acquire#1"
        stale = client.call("cancel", {"op": first.op, "scope": scope, "expected": 1})
        assert stale.data["cancelled"] is False
        assert stale.data["reason"] == "scope not active"
        assert stale.data["active_path"] == path
        assert scoped_requests == []
        assert not released.is_set()
        accepted = client.call(
            "cancel", {"op": second.op, "scope": scope, "expected": 1}
        )
        assert accepted.data["cancelled"] is True
        execution.join()
        assert execution.snapshot().status == "completed"
        assert partials == [False, True]
        assert scoped_requests == [2]
    finally:
        released.set()
        try:
            if execution is not None:
                execution.join()
                assert execution.snapshot().error is None, execution.snapshot().error
        finally:
            client.context.session.close()


def test_recipe_reads_partial_completion_without_stop_intent_or_cancel_ack(
    tmp_path: Path,
) -> None:
    gui = SyntheticGui(partial_first=True)
    partials: list[bool] = []

    @recipe("synthetic", "Observe GUI completion independently of control intent")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        return await run_twice(session, inputs, partials)

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.join()
        assert execution.snapshot().status == "completed"
        assert partials == [True, False]
        assert not [
            method
            for method, _ in client.transport.sent
            if method == "operation.cancel_scope"
        ]
    finally:
        client.context.session.close()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_stopped_script_await_unwinds_author_and_preserves_cleanup_error(
    tmp_path: Path,
    cleanup_fails: bool,
) -> None:
    gui = SyntheticGui(hold=True)
    unwinding: list[BaseException | None] = []
    continued: list[bool] = []

    @recipe("synthetic", "Stop a value-bearing await after partial acquisition")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        try:
            await tab.run()
            continued.append(True)
            return Report(count=inputs.count)
        finally:
            unwinding.append(sys.exception())
            tab.save()
            if cleanup_fails:
                raise ValueError("cleanup failed")

    client = make_client(tmp_path, gui.respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        assert gui.started.wait(3)
        client.call("cancel", {"execution": execution.snapshot().execution})
        execution.join()
        snapshot = execution.snapshot()
        assert continued == []
        assert len(unwinding) == 1
        assert isinstance(unwinding[0], ScriptCancelled)
        assert isinstance(unwinding[0], Exception)
        assert snapshot.status == "cancelled"
        assert snapshot.outcome is not None
        assert snapshot.outcome.report is None
        assert len(snapshot.outcome.runs) == 1
        assert snapshot.outcome.runs[0].stop_requested
        assert snapshot.outcome.runs[0].run_id == "native-1"
        assert snapshot.outcome.runs[0].status == "completed"
        assert len(snapshot.outcome.runs[0].saves) == 1
        if cleanup_fails:
            assert snapshot.error is not None
            assert (snapshot.error.type, snapshot.error.message) == (
                "ValueError",
                "cleanup failed",
            )
        else:
            assert snapshot.error is None
    finally:
        client.context.session.close()


@pytest.mark.parametrize("await_kind", ["analyze", "writeback"])
@pytest.mark.parametrize("save_fails", [False, True])
def test_cancel_pending_value_await_unwinds_through_save_scope(
    tmp_path: Path, await_kind: Literal["analyze", "writeback"], save_fails: bool
) -> None:
    gui = SyntheticGui()
    analysis_started = Event()
    unwinding: list[BaseException | None] = []
    continued: list[bool] = []

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "operation.await" and params["operation_id"] == 100:
            analysis_started.set()
            return (
                {"reason": "completed", "status": "cancelled"}
                if gui.cancelled.is_set()
                else {"reason": "timeout"}
            )
        return gui.respond(method, params)

    @recipe("synthetic", "Cancel a pending value-bearing await")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        await tab.run()
        with tab.save_on_exit():
            try:
                await tab.analyze("primary", result=Fit)
                if await_kind == "writeback":
                    await tab.ask_writeback()
                continued.append(True)
                return Report(count=inputs.count)
            finally:
                unwinding.append(sys.exception())

    # Only the analysis case holds the operation; writeback reaches a real question.
    client = make_client(
        tmp_path,
        respond if await_kind == "analyze" else gui.respond,
        recipes=(synthetic,),
    )
    if save_fails:
        client.transport.replies["tab.save_artifacts"] = {
            "ok": False,
            "error": {"code": "internal", "message": "save refused"},
        }
    try:
        execution = start(client, "synthetic")
        if await_kind == "analyze":
            assert analysis_started.wait(3)
        else:
            execution.wait(3)
            assert execution.snapshot().pending_question is not None
        execution.cancel()
        execution.join()
        snapshot = execution.snapshot()
        assert continued == []
        assert len(unwinding) == 1
        assert isinstance(unwinding[0], ScriptCancelled)
        assert snapshot.status == "cancelled"
        assert snapshot.outcome is not None
        assert snapshot.outcome.report is None
        assert len(snapshot.outcome.runs) == 1
        assert not snapshot.outcome.runs[0].stop_requested
        assert len(snapshot.outcome.runs[0].saves) == (0 if save_fails else 1)
        if save_fails:
            full = client.call(
                "status", {"execution": snapshot.execution, "detail": "full"}
            )
            assert full["error"] == {
                "type": "GuiRpcError",
                "phase": "image_save",
                "message": "GUI Error (internal): save refused",
                "recovery": None,
            }
            assert full["outcome"]["runs"][0]["save_errors"] == [full["error"]]
        else:
            assert snapshot.error is None
    finally:
        client.context.session.close()


@pytest.mark.parametrize(
    ("stopped", "source", "snapshot_fails", "expected"),
    [
        (True, 1, False, True),
        (False, 1, False, False),
        (True, None, False, False),
        (True, 99, False, False),
        (True, 1, True, False),
    ],
)
def test_failed_run_retains_only_its_own_frontend_stop_facts(
    tmp_path: Path,
    stopped: bool,
    source: int | None,
    snapshot_fails: bool,
    expected: bool,
) -> None:
    gui = SyntheticGui()
    errors: list[GuiRpcError] = []

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "operation.await" and params["operation_id"] == 1:
            return {"reason": "completed", "status": "failed", "error": "core failed"}
        if method == "tab.snapshot" and gui.runs == 1:
            if snapshot_fails:
                return {"tabs": []}
            return {
                "tabs": [
                    {
                        "tab_id": "tab-1",
                        "adapter_name": "synthetic",
                        "interaction": {"is_running": False, "is_analyzing": False},
                        "raw_data": {"run_id": None, "saved": False},
                        "result_state": {
                            "available": False,
                            "source_operation_id": source,
                            "stop_requested": stopped,
                        },
                    }
                ]
            }
        return gui.respond(method, params)

    @recipe("synthetic", "Retain failed Run facts without contaminating another Run")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        tab = session.open_tab("synthetic")
        try:
            await tab.run()
        except GuiRpcError as error:
            errors.append(error)
        await tab.run()
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        execution.join()
        snapshot = execution.snapshot()
        assert snapshot.status == "completed", snapshot.error
        assert len(errors) == 1
        assert str(errors[0]) == "core failed"
        assert errors[0].reason == "operation_failed"
        assert snapshot.outcome is not None
        first, second = snapshot.outcome.runs
        assert first.status == "failed"
        assert first.run_id is None
        assert first.stop_requested is expected
        assert second.status == "completed"
        assert not second.stop_requested
    finally:
        client.context.session.close()


def test_script_cancel_preserves_real_operation_failure(tmp_path: Path) -> None:
    gui = SyntheticGui(hold=True)
    cleaned: list[bool] = []

    def respond(method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "operation.await" and gui.cancelled.is_set():
            return {
                "reason": "completed",
                "status": "failed",
                "error": "acquisition failed",
            }
        return gui.respond(method, params)

    @recipe("synthetic", "Keep operation errors during cancellation")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        try:
            await session.open_tab("synthetic").run()
            return Report(count=inputs.count)
        finally:
            cleaned.append(True)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    try:
        execution = start(client, "synthetic")
        assert gui.started.wait(3)
        execution.cancel()
        execution.join()
        snapshot = execution.snapshot()
        assert cleaned == [True]
        assert snapshot.status == "cancelled"
        assert snapshot.error is not None
        assert snapshot.error.type == "GuiRpcError"
        assert snapshot.error.message == "acquisition failed"
        assert snapshot.outcome is not None
        assert snapshot.outcome.report is None
        assert snapshot.outcome.runs[0].status == "failed"
        assert snapshot.outcome.runs[0].stop_requested
    finally:
        client.context.session.close()
