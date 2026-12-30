"""Workflow wire commands over the measure session's single headless owner."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from typing import TYPE_CHECKING, TypedDict

from pydantic import JsonValue, TypeAdapter, ValidationError

from zcu_tools.experiment.workflows import (
    Actor,
    InvalidRunState,
    QuestionMismatch,
    RunMismatch,
)
from zcu_tools.gui.app.measure.services.workflow_control import (
    WorkflowControlFacet,
    WorkflowTabSnapshot,
)
from zcu_tools.gui.form import FormErrors
from zcu_tools.gui.form_adapter import view
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

from ..form_errors import recipe_form_errors
from ..form_observation import FormObservation, form_observation
from ..workflow_types import project_record, project_status
from ._draft_ops import decode_draft_ops
from ._wire_values import cancel_scope_arguments

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


@contextmanager
def _workflow_errors() -> Generator[None]:
    try:
        with recipe_form_errors():
            yield
    except RunMismatch as exc:
        raise RemoteError(
            ErrorCode.PRECONDITION_FAILED,
            str(exc),
            reason="run_mismatch",
            data={"expected": exc.expected, "actual": exc.actual},
        ) from exc
    except QuestionMismatch as exc:
        raise RemoteError(
            ErrorCode.PRECONDITION_FAILED,
            str(exc),
            reason="question_mismatch",
            data={"pending_request_id": exc.pending_request_id},
        ) from exc
    except InvalidRunState as exc:
        raise RemoteError(
            ErrorCode.PRECONDITION_FAILED,
            str(exc),
            reason="invalid_run_state",
            data={"action": exc.action, "lifecycle": exc.lifecycle},
        ) from exc


def _tab(control: WorkflowControlFacet, tab_id: str) -> WorkflowTabSnapshot:
    for tab in control.tabs():
        if tab.tab_id == tab_id:
            return tab
    raise RemoteError(ErrorCode.INVALID_PARAMS, f"Unknown workflow tab: {tab_id}")


def _run(control: WorkflowControlFacet, run_id: str) -> WorkflowTabSnapshot:
    for tab in control.tabs():
        if tab.run_id == run_id:
            return tab
    raise RunMismatch(run_id, None)


def _snapshot(tab: WorkflowTabSnapshot) -> dict[str, object]:
    """Project one tab; a waiting Ask appears only as pending_question."""
    exchange = tab.last_exchange
    return {
        "tab_id": tab.tab_id,
        "name": tab.name,
        "run_id": tab.run_id,
        "operation_id": tab.operation_id,
        "status": project_status(tab.status),
        "busy": tab.busy,
        "error": tab.error,
        "pending_question": tab.pending_question,
        "last_exchange": None
        if exchange is None or exchange.state == "waiting"
        else {
            "question": exchange.question,
            "answer": exchange.answer,
            "state": exchange.state,
        },
    }


def _valid[T](result: T | FormErrors) -> T:
    if isinstance(result, FormErrors):
        raise RemoteError(
            ErrorCode.INVALID_PARAMS,
            "Invalid workflow form input",
            reason="form_errors",
            data={
                "messages": [
                    {"path": list(path), "message": message}
                    for path, message in result.messages.items()
                ]
            },
        )
    return result


def h_workflow_open(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Open params.name and return its tab snapshot; unknown names are invalid_params."""
    control = adapter.workflow_control
    name = str(params["name"])
    if name not in control.names():
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"Unknown workflow: {name}")
    tab_id = control.open(name)
    return _snapshot(_tab(control, tab_id))


def h_workflow_close(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Close params.tab_id if idle; return closed=False while the owner is busy."""
    tab_id = str(params["tab_id"])
    _tab(adapter.workflow_control, tab_id)
    return {"tab_id": tab_id, "closed": adapter.workflow_control.close(tab_id)}


def h_workflow_status(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Read params.run_id or all tabs/catalog; stale native targets keep run_mismatch."""
    control = adapter.workflow_control
    run_id = params.get("run_id")
    if run_id is None:
        return {
            "names": list(control.names()),
            "tabs": [_snapshot(tab) for tab in control.tabs()],
        }
    with _workflow_errors():
        return _snapshot(_run(control, str(run_id)))


def h_workflow_start(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Run params.tab_id's current drafts; return its new run_id and pending operation_id.

    The Plan is shown before the run starts, once only the hardware gate can refuse;
    a view failure starts nothing. Earlier refusals leave the view alone.
    """
    tab_id = str(params["tab_id"])
    control = adapter.workflow_control
    _tab(control, tab_id)
    with _workflow_errors():
        show_plan = partial(adapter.render_view.select_workflow_form, tab_id, "plan")
        operation = _valid(control.start(tab_id, before_submit=show_plan))
    return {
        "tab_id": tab_id,
        "run_id": _tab(control, tab_id).run_id,
        "operation_id": operation,
    }


class WorkflowForms(TypedDict):
    """Both complete drafts after their sources were replaced."""

    plan: FormObservation
    tunables: FormObservation


def _replace_sources(
    adapter: RemoteControlAdapter, tab_id: str, replace: Callable[[str], None]
) -> WorkflowForms:
    control = adapter.workflow_control
    _tab(control, tab_id)
    with _workflow_errors():
        replace(tab_id)
    adapter.render_view.select_workflow_form(tab_id, "plan")
    env = control.form_env(tab_id, "plan")
    plan = control.form_state(tab_id, "plan")
    tunables = control.form_state(tab_id, "tunables")
    return {
        "plan": form_observation(view(plan.input, plan.preview(env))),
        "tunables": form_observation(view(tunables.input, tunables.preview(env))),
    }


def h_workflow_refresh_sources(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> WorkflowForms:
    """Do params.tab_id's Refresh: read devices, recapture sources, keep both drafts.

    A busy workflow is invalid_run_state; device refusals keep their own reason.
    Success shows the Plan.
    """
    replace = adapter.workflow_control.prepare_forms
    return _replace_sources(adapter, str(params["tab_id"]), replace)


def h_workflow_reset_cfg(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> WorkflowForms:
    """Do params.tab_id's Defaults: read devices, recapture, rebuild both drafts.

    Refusals match h_workflow_refresh_sources and leave both drafts unchanged.
    Success shows the Plan.
    """
    replace = adapter.workflow_control.reset_forms
    return _replace_sources(adapter, str(params["tab_id"]), replace)


def h_workflow_tunables(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Apply params.batch logical ops and return native revision/values or form_errors.

    An empty batch submits the run's current tunables draft unchanged. A refused
    op keeps the ops before it in that draft and submits nothing. The Tunables are
    shown first, for any batch.
    """
    run_id = str(params["run_id"])
    control = adapter.workflow_control
    with _workflow_errors():
        tab = _run(control, run_id)
        ops = decode_draft_ops(params["batch"])
        adapter.render_view.select_workflow_form(tab.tab_id, "tunables")
        applied = control.apply_tunables(run_id, ops, actor=Actor("agent", "rpc"))
        snapshot = _valid(applied)
    return {
        "tab_id": tab.tab_id,
        "run_id": run_id,
        "revision": snapshot.revision,
        "values": snapshot.values,
    }


def h_workflow_cancel(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Cancel params.scope, the workflow root by default; retain the snapshot."""
    run_id = str(params["run_id"])
    scope, expected = cancel_scope_arguments(params)
    with _workflow_errors():
        result = adapter.workflow_control.cancel(run_id, scope, expected=expected)
        return {**_snapshot(_run(adapter.workflow_control, run_id)), **asdict(result)}


def h_workflow_stop(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Request Stop for params.run_id; lease release still awaits owner terminal delivery."""
    run_id = str(params["run_id"])
    with _workflow_errors():
        adapter.workflow_control.stop(run_id)
        return _snapshot(_run(adapter.workflow_control, run_id))


def h_workflow_records(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Read params.run_id commits strictly after nonnegative params.since, default zero."""
    run_id, since = str(params["run_id"]), int(str(params.get("since", 0)))
    if since < 0:
        raise RemoteError(ErrorCode.INVALID_PARAMS, "since must be nonnegative")
    with _workflow_errors():
        tab = _run(adapter.workflow_control, run_id)
        records = adapter.workflow_control.records(run_id, since=since)
    return {
        "tab_id": tab.tab_id,
        "run_id": run_id,
        "records": [project_record(record) for record in records],
    }


def h_workflow_figures(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """List params.run_id retained Plots names without rendering, including terminal runs."""
    run_id = str(params["run_id"])
    with _workflow_errors():
        tab = _run(adapter.workflow_control, run_id)
        names = adapter.workflow_control.figures(run_id)
    return {"tab_id": tab.tab_id, "run_id": run_id, "names": list(names)}


def h_workflow_figure(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Render params.run_id/name to png_b64; unknown names are invalid_params/unknown_figure."""
    run_id, name = str(params["run_id"]), str(params["name"])
    with _workflow_errors():
        tab = _run(adapter.workflow_control, run_id)
        try:
            png = adapter.workflow_control.figure_png(run_id, name)
        except KeyError as exc:
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"Unknown figure: {name}",
                reason="unknown_figure",
            ) from exc
    return {
        "tab_id": tab.tab_id,
        "run_id": run_id,
        "name": name,
        "png_b64": b64encode(png).decode("ascii"),
    }


def h_workflow_answer(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Submit params.run_id/answer on the retained operation; return its pending receipt.

    Engine/driver JSON validation errors become invalid_params/answer_validation.
    The owner, not this adapter, owns answer typing and lifecycle rules.
    """
    run_id = str(params["run_id"])
    answer = TypeAdapter(JsonValue).validate_python(params["answer"])
    with _workflow_errors():
        tab = _run(adapter.workflow_control, run_id)
        try:
            operation = adapter.workflow_control.answer(
                run_id, answer, request_id=str(params["request_id"])
            )
        except (ValidationError, TypeError) as exc:
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                str(exc),
                reason="answer_validation",
            ) from exc
    return {"tab_id": tab.tab_id, "run_id": run_id, "operation_id": operation}
