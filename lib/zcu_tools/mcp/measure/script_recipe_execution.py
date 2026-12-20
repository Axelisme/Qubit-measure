"""Worker lifetime and detached progress for async recipe declarations."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Condition, Event, Thread, current_thread
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from zcu_tools.core.script_protocol import Answer, Question
from zcu_tools.experiment import ScriptCancelled
from zcu_tools.experiment.scope import parse_cancel_scope
from zcu_tools.experiment.script_host import ScriptStatus
from zcu_tools.experiment.stop_signal import CancelResult
from zcu_tools.mcp.core.reply import PngImage, ToolReply
from zcu_tools.mcp.measure.operation_wait import (
    MAX_WAIT_SECONDS,
    OperationProgress,
    wait_timeout,
)
from zcu_tools.mcp.measure.recipe_api import (
    RecipeDeclaration,
    RecipeOutcome,
    RecipeRun,
)
from zcu_tools.mcp.measure.recipe_contracts import RecipeNeedsParameters
from zcu_tools.mcp.measure.recipe_details import RecipeFailure, RecipeRunDetail
from zcu_tools.mcp.measure.recipe_form import RecipeFormError
from zcu_tools.mcp.measure.recipe_host import RecipeHost, RecipeHostFactory
from zcu_tools.mcp.measure.recipe_runtime import PendingAnalysis, ScopeProjection
from zcu_tools.mcp.measure.recipe_writeback import WritebackQuestion
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

logger = logging.getLogger(__name__)
SCRIPT_TERMINAL = frozenset({"completed", "cancelled", "failed", "needs_parameters"})


@dataclass(frozen=True)
class ScriptPendingQuestion:
    """An explicit handoff, with evidence separate from response metadata.

    request_id uniquely identifies this ask. question_type is its authored class
    name. question retains evidence; answer_schema describes only reply fields.
    """

    request_id: str
    question_type: str
    question: Question[Answer]
    answer_schema: dict[str, JsonValue]


@dataclass(frozen=True)
class ScriptRecipeSnapshot:
    """Immutable local progress, without driving author code or sending RPCs.

    execution is session-local; recipe is its declaration name and path the
    absolute file it was loaded from. status follows the shared scheduler:
    waiting means an explicit Ask awaits an answer.
    phase is preparing before host binding, waiting while live, or terminal.
    pending_question exists only at explicit ask. pending_analysis identifies
    the GUI-owned interactive operation while status is interactive; no second
    runner is started. outcome exists at terminal except for needs_parameters;
    cancelled outcomes suppress report, retaining all runs and any error.
    cancel_requested records script-stop intent, not completion of GUI cleanup.
    details retains detached per-Run conditions, analyses and explicit proposals.
    missing lists authored parameter paths only at needs_parameters terminal;
    that state has no outcome/error and releases registry admission.
    preflight_runs retains its Run history, including prior Saves and failures.
    parameter_errors retains owner cfg paths/reasons for preflight rejection;
    an empty tuple means no cfg diagnostics were supplied.
    input_schema is the JSON schema the rejected inputs had to match; None unless
    the recipe failed on its inputs.
    active_path is the detached local host path; status adds the live GUI tail.
    finished_at is the UTC ISO-8601 terminal publication time, or None while live.
    """

    execution: str
    recipe: str
    path: str
    status: ScriptStatus | Literal["needs_parameters", "interactive"] = "running"
    phase: Literal["preparing", "waiting", "terminal"] = "preparing"
    pending_question: ScriptPendingQuestion | None = None
    pending_analysis: PendingAnalysis | None = None
    outcome: RecipeOutcome[BaseModel] | None = None
    error: RecipeFailure | None = None
    cancel_requested: bool = False
    missing: tuple[str, ...] = ()
    parameter_errors: tuple[RecipeFormError, ...] = ()
    input_schema: dict[str, Any] | None = None
    preflight_runs: tuple[RecipeRun, ...] = ()
    details: tuple[RecipeRunDetail, ...] = ()
    active_path: str = "recipe"
    finished_at: str | None = None


class ScriptRecipeExecution:
    """Own one author worker and the production shared async host.

    path is the absolute file definition came from, retained for replies only.
    Inputs validate before the factory binds a GUI. Controls are acknowledged by
    the scheduler, never by running author code on the caller thread. Teardown
    cooperatively stops and drains operations; finally remains on this worker.
    """

    def __init__(
        self,
        tools: MeasureToolContext,
        path: Path,
        definition: RecipeDeclaration,
        arguments: Mapping[str, object],
        *,
        host_factory: RecipeHostFactory,
    ) -> None:
        self._tools = tools
        self._definition = definition
        self._arguments = deepcopy(dict(arguments))
        self._host_factory = host_factory
        self._host: RecipeHost | None = None
        self._condition = Condition()
        self._cancelled = Event()
        self._progress = ScriptRecipeSnapshot(
            f"recipe-{uuid4()}", definition.name, str(path)
        )
        self._interaction_done: dict[int, bool] = {}
        self._delivered_writeback_images: str | None = None
        self._worker = Thread(target=self._run, daemon=True)
        try:
            self._worker.start()
        except (RuntimeError, OSError) as error:
            self._finish(None, error)

    def snapshot(self) -> ScriptRecipeSnapshot:
        """Read detached progress; report identity is retained, the rest is copied."""
        with self._condition:
            return replace(
                self._progress,
                pending_question=deepcopy(self._progress.pending_question),
                input_schema=deepcopy(self._progress.input_schema),
                details=self._host.runtime.details() if self._host is not None else (),
                active_path=self._host.scheduler.active_path
                if self._host is not None
                else "recipe",
            )

    def wait(self, timeout: float) -> ToolReply:
        """Wait up to 300 seconds for an explicit handoff or terminal result.

        timeout must be between zero and 300 seconds. Expiry returns current progress;
        it never cancels work, supplies an answer, or reconnects to the GUI.
        """
        timeout = wait_timeout(timeout)
        began = time.monotonic()
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self._progress.status in SCRIPT_TERMINAL
                    or self._progress.status in {"waiting", "interactive"}
                ),
                timeout,
            )
            return ToolReply(
                {**asdict(self.snapshot()), "elapsed_s": time.monotonic() - began},
                images=self._wait_images(),
                is_error=self._progress.status == "failed",
            )

    def _wait_images(self) -> tuple[PngImage, ...]:
        host = self._host
        images = host.runtime.images() if host is not None else ()
        pending = self._progress.pending_question
        return (
            images
            if pending is None
            else (*images, *self.take_question_images(pending.request_id))
        )

    def take_question_images(self, request_id: str) -> tuple[PngImage, ...]:
        """Claim the current question's PNGs once, for the matching reply."""
        with self._condition:
            pending = self._progress.pending_question
            if (
                pending is None
                or pending.request_id != request_id
                or self._delivered_writeback_images == request_id
                or not isinstance(pending.question, WritebackQuestion)
            ):
                return ()
            self._delivered_writeback_images = request_id
            return pending.question.images

    def answer_and_wait(
        self, mapping: Mapping[str, object], *, timeout: object = MAX_WAIT_SECONDS
    ) -> ToolReply:
        """Deliver {request_id, answer} after validating the exact pending question.

        Late/duplicate IDs and absent questions return accepted=False, reason
        and pending_request_id, without consuming a question. Invalid fields or
        writeback choices raise and preserve the request. The shared host owns
        validation and delivery. timeout is 0 to 300 seconds after acknowledgement.
        An invalid budget raises before delivery.
        """
        budget = wait_timeout(timeout)
        if set(mapping) != {"request_id", "answer"}:
            raise ValueError("Answers require exactly request_id and answer")
        request_id = TypeAdapter(str).validate_python(mapping["request_id"])
        if not request_id:
            raise ValueError("request_id must be nonempty")
        answer = TypeAdapter(dict[str, object]).validate_python(mapping["answer"])
        with self._condition:
            host = self._host
            pending = self._progress.pending_question
        if host is None or pending is None:
            return self._rejected_answer(None)

        def deliver() -> ToolReply | None:
            with self._condition:
                pending = self._progress.pending_question
            if pending is None or pending.request_id != request_id:
                return self._rejected_answer(pending.request_id if pending else None)
            host.scheduler.answer(request_id, answer)
            with self._condition:
                # Retire the acknowledged request before the author coroutine resumes.
                status = "interactive" if self._progress.pending_analysis else "running"
                self._progress = replace(
                    self._progress, status=status, pending_question=None
                )
                self._condition.notify_all()
            return None

        try:
            rejected = host.scheduler.control(deliver)
        except RuntimeError:
            if host.scheduler.status in SCRIPT_TERMINAL:
                return self._rejected_answer(None)
            raise
        if rejected is not None:
            return rejected
        return self.wait(budget)

    def owns_interaction(self, op: int) -> bool:
        """Retain the owner through done, including analysis failures."""
        with self._condition:
            return op in self._interaction_done

    def interaction_done_and_wait(self, op: int, timeout: float) -> ToolReply:
        """Retire the acknowledged GUI handle and wait 0 to 300 seconds.

        Reject an invalid budget before retiring the handoff.
        """
        timeout = wait_timeout(timeout)
        with self._condition:
            self._interaction_done[op] = True
            analysis = self._progress.pending_analysis
            if analysis is not None and analysis.op == op:
                status = (
                    "running"
                    if self._progress.status == "interactive"
                    else self._progress.status
                )
                self._progress = replace(
                    self._progress, status=status, pending_analysis=None
                )
                self._condition.notify_all()
        return self.wait(timeout)

    @staticmethod
    def _rejected_answer(pending_request_id: str | None) -> ToolReply:
        return ToolReply(
            {
                "accepted": False,
                "reason": "No pending question for this request id",
                "pending_request_id": pending_request_id,
            }
        )

    def run_progress(self) -> OperationProgress:
        """Read live acquisition fields, or none outside a current Run."""
        with self._condition:
            host = self._host
            if host is None or self._progress.status != "running":
                return {}
        return host.runtime.run_progress()

    def observed_run_progress(self) -> OperationProgress:
        """Read the latest Run progress without waiting for the host or GUI."""
        with self._condition:
            if self._host is None or self._progress.status != "running":
                return {}
            return self._host.runtime.observed_run_progress()

    def scope_status(self) -> ScopeProjection:
        """Read composite active_path and structured live_paths without driving code."""
        with self._condition:
            host = self._host
        if host is None:
            path = f"recipe:{self._definition.name}"
            return ScopeProjection(path, [path])
        return host.runtime.scope_status()

    @property
    def active_path(self) -> str:
        """Read local scopes plus the active GUI Run tail, without driving author code."""
        with self._condition:
            host = self._host
        return "recipe" if host is None else host.runtime.active_path

    def cancel(
        self,
        scope: str = "recipe",
        *,
        expected: int | None = None,
        op: int | None = None,
    ) -> ToolReply:
        """Acknowledge one matching scope, retaining the execution snapshot.

        Script stop survives initial binding. Run retains tab.run-only admission;
        schedule/acquire delegate to its exact GUI handle. An op target must
        still be that current handle; historical registry ownership cannot
        retarget it. Other scopes use the local host resolver. Refusal never
        cancels a later operation or script.
        """
        label, sequence = parse_cancel_scope(scope, expected)
        with self._condition:
            host = self._host
            terminal = self._progress.status in SCRIPT_TERMINAL
            if terminal or host is None:
                accepted = not terminal and label == "recipe" and sequence is None
                reason = (
                    "scope cancellation requested"
                    if accepted
                    else "sequence mismatch"
                    if label == "recipe" and sequence is not None
                    else "scope not active"
                    if op is not None
                    else "no run in progress"
                    if label in {"run", "schedule", "acquire"}
                    else "scope not active"
                )
                result = CancelResult(accepted, reason, "recipe")
                if accepted:
                    self._cancelled.set()
                    self._progress = replace(self._progress, cancel_requested=True)
            else:
                result = None
        if result is None:
            assert host is not None
            result = host.runtime.cancel(scope, expected=expected, op=op)
            if result.cancelled and label == "recipe":
                with self._condition:
                    self._cancelled.set()
                    self._progress = replace(self._progress, cancel_requested=True)
        return ToolReply({**asdict(self.snapshot()), **asdict(result)})

    def close(self) -> None:
        """Request cooperative script cancellation; join drains the original worker."""
        self.cancel()

    def join(self) -> None:
        """Join the author worker and its executor drain, avoiding recursive join."""
        if self._worker.ident is not None and self._worker is not current_thread():
            self._worker.join()

    def _changed(self) -> None:
        host = self._host
        if host is None:
            return
        request = host.scheduler.pending_question
        pending = (
            ScriptPendingQuestion(
                request.request_id,
                type(request.question).__name__,
                request.question,
                request.answer_type.model_json_schema(),
            )
            if request is not None
            else None
        )
        analysis = host.runtime.pending_analysis
        with self._condition:
            if analysis is not None and self._interaction_done.setdefault(
                analysis.op, False
            ):
                analysis = None
            if self._progress.status not in SCRIPT_TERMINAL:
                self._progress = replace(
                    self._progress,
                    status="waiting"
                    if pending
                    else "interactive"
                    if analysis
                    else "running",
                    pending_analysis=analysis,
                    phase="waiting",
                    pending_question=pending,
                )
                self._condition.notify_all()

    def _run(self) -> None:
        report: BaseModel | None = None
        error: Exception | None = None
        input_schema: dict[str, Any] | None = None
        try:
            try:
                inputs = self._definition.inputs.model_validate(self._arguments)
            except ValidationError:
                input_schema = self._definition.input_schema()
                raise
            host = self._host_factory(self._tools, self._changed, self._definition.name)
            with self._condition:
                self._host = host
            if self._cancelled.is_set():
                host.scheduler.cancel()
            report = host.scheduler.run(
                self._definition.coroutine(host.session, inputs)
            )
        except ScriptCancelled as failure:
            error = failure
        except RecipeNeedsParameters as failure:
            error = failure
        except Exception as failure:
            logger.exception("Script recipe execution failed")
            error = failure
        self._finish(report, error, input_schema=input_schema)

    def _finish(
        self,
        report: BaseModel | None,
        error: Exception | None,
        *,
        input_schema: dict[str, Any] | None = None,
    ) -> None:
        host = self._host
        cancelled = (
            isinstance(error, ScriptCancelled)
            or self._cancelled.is_set()
            or (host is not None and host.scheduler.status == "cancelled")
        )
        status = (
            "cancelled" if cancelled else "failed" if error is not None else "completed"
        )
        runs = host.runtime.runs() if host is not None else ()
        if isinstance(error, RecipeNeedsParameters) and not cancelled:
            with self._condition:
                self._progress = replace(
                    self._progress,
                    status="needs_parameters",
                    phase="terminal",
                    finished_at=datetime.now(timezone.utc).isoformat(),
                    pending_question=None,
                    missing=tuple(item.parameter for item in error.missing),
                    parameter_errors=error.parameter_errors,
                    preflight_runs=runs,
                    outcome=None,
                    error=None,
                )
                self._condition.notify_all()
            return
        diagnostic = None
        if error is not None and not isinstance(error, ScriptCancelled):
            diagnostic = (
                host.runtime.failure(error)
                if host is not None
                else RecipeFailure(type(error).__name__, str(error))
            )
        with self._condition:
            self._progress = replace(
                self._progress,
                status=status,
                phase="terminal",
                finished_at=datetime.now(timezone.utc).isoformat(),
                pending_question=None,
                outcome=RecipeOutcome(status, None if cancelled else report, runs),
                error=diagnostic,
                input_schema=input_schema,
            )
            self._condition.notify_all()
