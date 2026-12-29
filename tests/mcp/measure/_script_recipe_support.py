"""Synthetic GUI wire collaborator and declaration startup for recipe contracts."""

from collections.abc import Mapping
from threading import Event
from time import monotonic

from pydantic import BaseModel, Field
from zcu_tools.gui.form import FormModel
from zcu_tools.mcp.core.reply import ToolReply
from zcu_tools.mcp.measure.operation_wait import MAX_WAIT_SECONDS
from zcu_tools.mcp.measure.script_recipe_execution import (
    SCRIPT_TERMINAL,
    ScriptRecipeExecution,
    ScriptRecipeSnapshot,
)

from ._support import MeasureClient


class Inputs(FormModel):
    count: int = Field(description="Synthetic repetition count")


class Report(BaseModel):
    count: int


class Fit(BaseModel):
    estimate: float


class SyntheticGui:
    """A wire collaborator; no production recipe or instrument dependencies."""

    def __init__(self, *, hold: bool = False, partial_first: bool = False) -> None:
        self.hold = hold
        self.partial_first = partial_first
        self.started = Event()
        self.cancelled = Event()
        self.runs = 0

    def respond(self, method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "draft.describe":
            return {
                "path": [],
                "target": None,
                "children": [],
                "input_present": True,
                "input": {"count": 9},
                "value": {"count": 9},
                "errors": [],
                "value_status": "available",
                "selector": None,
                "source": None,
                "readonly": False,
            }
        if method == "draft.read":
            return {"errors": []}
        if method == "tab.new":
            return {"tab_id": "tab-1"}
        if method in {"tab.reset_cfg", "draft.edit"}:
            return {"errors": [], "changed": True}
        return self._operation(method, params)

    def _operation(self, method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "tab.run_start":
            self.runs += 1
            self.started.set()
            return {"operation_id": self.runs}
        if method in {"tab.analyze", "tab.post_analyze"}:
            return {"operation_id": 100}
        if method == "operation.await":
            if (
                self.hold
                and params["operation_id"] != 100
                and not self.cancelled.is_set()
            ):
                return {"reason": "pending"}
            return {
                "reason": "completed",
                "status": "cancelled"
                if self.cancelled.is_set() and params["operation_id"] != 100
                else "finished",
            }
        if method in {"tab.cancel", "tab.analyze_cancel", "operation.cancel"}:
            self.cancelled.set()
            return {"status": "requested"}
        return self._snapshots(method, params)

    def _snapshots(self, method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "operation.progress":
            return {"active": False, "bars": []}
        if method == "tab.snapshot":
            return {
                "tabs": [
                    {
                        "tab_id": "tab-1",
                        "adapter_name": "synthetic",
                        "interaction": {"is_running": False, "is_analyzing": False},
                        "raw_data": {"run_id": f"native-{self.runs}", "saved": False},
                        "result_state": {
                            "available": True,
                            "source_operation_id": self.runs,
                            "stop_requested": self.cancelled.is_set()
                            or (self.partial_first and self.runs == 1),
                        },
                    }
                ]
            }
        return self._artifacts(method, params)

    def _artifacts(self, method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "tab.writeback_preview":
            return {
                "has_draft": True,
                "items": [
                    {
                        "id": "param-0",
                        "target_name": "Q1.freq",
                        "actual_path": "Q1.freq",
                        "proposed": 3.5,
                        "current": 2.0,
                        "stderr": None,
                        "note": None,
                        "kind": "parameter",
                    }
                ],
                "destination_context": {
                    "entry_name": "entry",
                    "point": "preview-context",
                },
            }
        if method == "tab.writeback_apply":
            return {
                "status": "completed",
                "items": [
                    {
                        "subtab_id": "analysis",
                        "id": "param-0",
                        "kind": "parameter",
                        "target": "Q1.freq",
                        "value": 3.5,
                        "destination": {"entry_name": "entry", "point": "point"},
                    }
                ],
                "error": None,
            }
        if method == "tab.get_analyze_result":
            return {"summary": {"estimate": 3.5}, "invalid": []}
        if method in {"tab.save_data", "tab.save_artifacts"}:
            sections = (
                ("measurement_data",)
                if method == "tab.save_data"
                else ("measurement_data", "analysis")
            )
            return {
                "run_id": f"native-{self.runs}",
                "artifacts": {
                    section: {
                        "results": {
                            "status": "Saved",
                            "members": {
                                "data": [
                                    {
                                        "format": "data_h5"
                                        if section == "measurement_data"
                                        else "json",
                                        "path": "/synthetic/output",
                                        "status": "saved",
                                        "error": None,
                                    }
                                ]
                            },
                        }
                    }
                    for section in sections
                },
            }
        raise AssertionError(f"Unexpected GUI request: {method}")


class MappingWritebackGui(SyntheticGui):
    """A wire owner offering a structured module candidate and counting writes."""

    def __init__(self) -> None:
        super().__init__()
        self.writes = 0

    def respond(self, method: str, params: dict[str, object]) -> dict[str, object]:
        reply = super().respond(method, params)
        if method == "tab.writeback_apply":
            self.writes += 1
            return {
                "status": "completed",
                "items": [
                    {
                        "subtab_id": "analysis",
                        "id": "param-0",
                        "kind": "module",
                        "target": "Q1.pi",
                        "value": {"pulse": {"gain": 0.2}},
                        "destination": {"entry_name": "entry", "point": "point"},
                    }
                ],
                "error": None,
            }
        if method == "tab.writeback_preview":
            return {
                **reply,
                "items": [
                    {
                        "id": "param-0",
                        "kind": "module",
                        "target_name": "Q1.pi",
                        "actual_path": "library:opaque.key",
                        "proposed": {"pulse": {"gain": 0.2}},
                    }
                ],
            }
        return reply


def wait_for_terminal(execution: ScriptRecipeExecution) -> ScriptRecipeSnapshot:
    """Return the submitted recipe's terminal snapshot, even on failure.

    Release any external blockers before calling. Fail on another handoff or if
    no terminal state is published within the 30-second watchdog.
    """
    deadline = monotonic() + 30.0
    # With no handoff left to resolve, the worker publishes a terminal snapshot.
    while True:
        execution.wait(min(3.0, max(0.0, deadline - monotonic())))
        snapshot = execution.snapshot()
        if snapshot.status in SCRIPT_TERMINAL:
            return snapshot
        assert snapshot.status != "waiting", (
            f"Recipe {snapshot.execution} unexpectedly handed off as {snapshot.status}"
        )
        assert monotonic() < deadline, (
            f"Recipe {snapshot.execution} did not publish a terminal state "
            f"within 30 s (last status: {snapshot.status})"
        )


def answer_and_wait(
    execution: ScriptRecipeExecution, mapping: Mapping[str, object]
) -> ToolReply:
    """Deliver an answer, then return its rejection or the next handoff's reply."""
    return execution.answer(mapping) or execution.wait(MAX_WAIT_SECONDS)


def answer_writeback(execution: ScriptRecipeExecution) -> None:
    """Accept the current public writeback question and require a terminal state."""
    execution.wait(3)
    pending = execution.snapshot().pending_question
    assert pending is not None
    answer_and_wait(
        execution,
        {
            "request_id": pending.request_id,
            "answer": {
                "accepted": True,
                "selections": [
                    {"id": item["id"]}
                    for item in pending.question.model_dump(mode="json")["proposal"][
                        "items"
                    ]
                ],
            },
        },
    )
    wait_for_terminal(execution)


def start(client: MeasureClient, name: str, count: int = 9) -> ScriptRecipeExecution:
    """Start the named make_client recipe through the session, without a tool call."""
    execution = client.context.session.recipes.start(
        client.context, client.recipe_path(name), {"count": count}
    )
    assert isinstance(execution, ScriptRecipeExecution)
    return execution
