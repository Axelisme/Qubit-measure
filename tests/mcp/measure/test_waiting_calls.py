"""Waiting tools leave the stdio server free for the calls sent behind them."""

import base64
import io
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from threading import Event
from typing import Any

import pytest
from zcu_tools.mcp.core.stdio_server import StdioLoopHooks, run_stdio_loop
from zcu_tools.mcp.measure.recipe_api import RecipeSession, recipe
from zcu_tools.mcp.measure.recipe_host import RecipeHost, create_recipe_host
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

from ._analyze_support import PNG, analysis_result_reply, analysis_start_reply
from ._save_report_support import analysis_report
from ._script_recipe_support import Fit, Inputs, Report, SyntheticGui
from ._support import MeasureClient, call_tool, make_client

type Call = tuple[str, dict[str, Any]]

_OTHER_CALL: Call = ("rpc_call", {"method": "entry.info", "params": {}})


def _serve(
    client: MeasureClient, *calls: Call, on_cleanup: Callable[[], None] | None = None
) -> dict[str, dict[str, Any]]:
    """Send every call at once, close stdin, and return each tool's result by name."""
    requests = [
        {
            "jsonrpc": "2.0",
            "id": name,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        for name, arguments in calls
    ]
    output = io.StringIO()
    run_stdio_loop(
        client.context.config,
        client.tools,
        hooks=StdioLoopHooks(on_cleanup=on_cleanup),
        input_stream=io.StringIO("".join(json.dumps(r) + "\n" for r in requests)),
        output_stream=output,
    )
    replies = [json.loads(line) for line in output.getvalue().splitlines()]
    return {reply["id"]: reply["result"] for reply in replies}


class _OperationGui:
    """A GUI whose operation 71 stays pending until some other call arrives."""

    def __init__(self, *, interactive: bool = False) -> None:
        self.other_call = Event()
        self._fixed: dict[str, dict[str, Any]] = {
            "operation.progress": {"active": False},
            "tab.analyze": analysis_start_reply({}, [], interactive=interactive),
            "tab.interact": {"operation_id": 71, "state": {}, "figure": None},
            "tab.get_analyze_result": analysis_result_reply("analysis", ["fit"], {}),
            "tab.save_artifacts": asdict(analysis_report("analysis", ["fit"])),
            "tab.writeback_preview": {
                "has_draft": False,
                "items": [],
                "destination_context": {},
            },
            "device.snapshot": {"snapshot": {"name": "flux", "info": {"value": 0.0}}},
            "device.setup": {"operation_id": 71},
            "tab.get_figure": {"png_b64": base64.b64encode(PNG).decode()},
        }

    def respond(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "entry.info":
            self.other_call.set()
            return {"project": "test"}
        if method == "operation.await":
            if self.other_call.is_set():
                return {"reason": "completed", "status": "finished"}
            return {"reason": "pending"}
        return self._fixed[method]


def _wait_on_operation(client: MeasureClient) -> Call:
    op = client.context.session.bind().expose_operation(71)
    return "wait", {"op": op, "timeout": 30}


def _wait_on_analysis(client: MeasureClient) -> Call:
    started = client.call("tab_analyze", {"tab": "t", "timeout": 0})
    return "wait", {"execution": started.data["execution"], "timeout": 30}


def _analyze(client: MeasureClient) -> Call:
    return "tab_analyze", {"tab": "t", "timeout": 30}


def _interact_done(client: MeasureClient) -> Call:
    client.call("tab_analyze", {"tab": "t", "timeout": 0})
    return "tab_interact", {"tab": "t", "payload": {"command": "done"}, "timeout": 30}


def _set_up_device(client: MeasureClient) -> Call:
    return "device_setup", {"name": "flux", "cfg": {"value": 1.0}}


@pytest.mark.parametrize(
    "begin",
    [_wait_on_operation, _wait_on_analysis, _analyze, _interact_done, _set_up_device],
)
def test_other_calls_run_while_a_call_waits_for_the_gui(
    tmp_path: Path,
    clients: list[MeasureClient],
    begin: Callable[[MeasureClient], Call],
) -> None:
    gui = _OperationGui(interactive=begin is _interact_done)
    client = make_client(tmp_path, gui.respond)
    clients.append(client)
    waiting = begin(client)

    replies = _serve(client, waiting, _OTHER_CALL)

    # The operation ends only because the later call reached the GUI.
    assert replies.keys() == {"rpc_call", waiting[0]}
    result = replies[waiting[0]]
    assert "isError" not in result, result
    assert json.loads(result["content"][0]["text"])["status"] == "finished"


@pytest.mark.parametrize("answers", [False, True])
def test_other_calls_run_while_a_recipe_call_waits(
    tmp_path: Path, clients: list[MeasureClient], answers: bool
) -> None:
    other_call = Event()
    gui = SyntheticGui()

    def respond(method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "entry.info":
            other_call.set()
            return {"project": "test"}
        return gui.respond(method, params)

    @recipe("synthetic", "Wait for another call")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        if answers:
            tab = session.open_tab("synthetic")
            await tab.run()
            await tab.analyze("primary", result=Fit)
            await tab.ask_writeback()
        assert other_call.wait(30), "the other call never ran"
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    clients.append(client)
    if answers:
        question = client.run_recipe("synthetic", {"count": 9}, timeout=30).data
        waiting: Call = (
            "answer_and_wait",
            {
                "execution": question["execution"],
                "request_id": question["pending_question"]["request_id"],
                "answer": {"accepted": True, "selections": []},
                "timeout": 30,
            },
        )
    else:
        waiting = (
            "recipe_run",
            {
                "path": str(client.recipe_path("synthetic")),
                "inputs": {"count": 9},
                "timeout": 30,
            },
        )

    replies = _serve(client, waiting, _OTHER_CALL)

    assert replies.keys() == {"rpc_call", waiting[0]}
    result = json.loads(replies[waiting[0]]["content"][0]["text"])
    assert result["status"] == "completed", result


@pytest.mark.parametrize("begin", [_wait_on_operation, _wait_on_analysis, _analyze])
def test_closing_stdin_ends_a_wait_with_session_closed(
    tmp_path: Path,
    clients: list[MeasureClient],
    begin: Callable[[MeasureClient], Call],
) -> None:
    client = make_client(tmp_path, _OperationGui().respond)
    clients.append(client)
    name, arguments = begin(client)

    result = _serve(
        client,
        (name, {**arguments, "timeout": 300}),
        on_cleanup=client.context.session.close,
    )[name]

    assert "MCP session is closed" in result["content"][0]["text"]


def test_recipe_run_binds_its_gui_before_the_next_call_starts(
    tmp_path: Path, clients: list[MeasureClient]
) -> None:
    order: list[str] = []
    next_call = Event()
    gui = SyntheticGui()

    def respond(method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "entry.info":
            order.append("next call")
            next_call.set()
            return {"project": "test"}
        return gui.respond(method, params)

    def bind(
        tools: MeasureToolContext, on_change: Callable[[], None], name: str
    ) -> RecipeHost:
        # Gives a next call that is not held back time to arrive first.
        next_call.wait(0.2)
        host = create_recipe_host(tools, on_change, name)
        order.append("bound")
        return host

    @recipe("synthetic", "Report at once")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        return Report(count=inputs.count)

    client = make_client(
        tmp_path, respond, recipes=(synthetic,), recipe_host_factory=bind
    )
    clients.append(client)
    path = str(client.recipe_path("synthetic"))

    replies = _serve(
        client, ("recipe_run", {"path": path, "inputs": {"count": 9}}), _OTHER_CALL
    )

    assert replies.keys() == {"recipe_run", "rpc_call"}
    assert order == ["bound", "next call"]


def test_closing_stdin_cancels_the_recipe_a_call_waits_for(
    tmp_path: Path, clients: list[MeasureClient]
) -> None:
    gui = SyntheticGui()
    running = Event()

    def respond(method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "operation.await":
            running.set()
            return {"reason": "pending"}
        return gui.respond(method, params)

    @recipe("synthetic", "Run without end")
    async def synthetic(session: RecipeSession, inputs: Inputs) -> Report:
        await session.open_tab("synthetic").run()
        return Report(count=inputs.count)

    client = make_client(tmp_path, respond, recipes=(synthetic,))
    clients.append(client)

    def close_during_run() -> None:
        assert running.wait(30), "the recipe never started its Run"
        client.context.session.close()

    result = _serve(
        client,
        (
            "recipe_run",
            {
                "path": str(client.recipe_path("synthetic")),
                "inputs": {"count": 9},
                "timeout": 300,
            },
        ),
        on_cleanup=close_during_run,
    )["recipe_run"]

    data = json.loads(result["content"][0]["text"])
    assert data["status"] in {"cancelled", "failed"}, data


def test_analyze_replies_once_results_images_and_writeback_are_ready(
    tmp_path: Path, clients: list[MeasureClient]
) -> None:
    gui = _OperationGui()
    questions = 0

    def respond(method: str, params: dict[str, Any]) -> dict[str, Any]:
        nonlocal questions
        if method == "operation.await":
            questions += 1
            if questions == 3:
                gui.other_call.set()
        return gui.respond(method, params)

    client = make_client(tmp_path, respond)
    clients.append(client)
    reply = call_tool(client.tools, "tab_analyze", {"tab": "t"})
    assert reply.data["status"] == "finished"
    assert reply.data["artifacts"], reply.data
    assert [image.data for image in reply.images] == [PNG]
    assert "tab.writeback_preview" in [method for method, _ in client.transport.sent]
