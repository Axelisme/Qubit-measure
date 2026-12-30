"""Run Save remote handlers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from pydantic import TypeAdapter, ValidationError

from zcu_tools.gui.app.measure.services import TabAction
from zcu_tools.gui.app.measure.services.form_contracts import CfgPreconditionError
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.context_types import CommandOrigin

from ..form_errors import cfg_error_to_remote
from ..load_types import project_load_outcome
from ..save_types import project_save_report
from ._common import follow_tab, require_tab_admission

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter

_ArtifactNames: TypeAdapter[list[str] | None] = TypeAdapter(list[str] | None)


def h_tab_run_start(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    tab_id = str(params["tab_id"])
    control = adapter.run_analyze_control
    require_tab_admission(adapter, tab_id, TabAction.RUN)
    try:
        follow_tab(adapter, tab_id, "run")
        operation_id = control.start_run(tab_id, origin=CommandOrigin("mcp"))
    except CfgPreconditionError as exc:
        raise cfg_error_to_remote(exc) from exc
    return {"operation_id": operation_id}


def h_tab_load_data(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    import dataclasses

    tab_id = str(params["tab_id"])
    control = adapter.run_analyze_control
    require_tab_admission(adapter, tab_id, TabAction.LOAD)
    outcome = control.load_tab_result(tab_id, str(params["data_path"]))

    snap = control.get_tab_snapshot(tab_id)
    interaction = snap.interaction
    assert interaction is not None
    result = project_load_outcome(outcome)
    result["has_run_result"] = bool(interaction.has_run_result)
    ap = None if snap.analysis is None else snap.analysis.params
    if ap is None:
        result["analyze_params"] = None
    elif dataclasses.is_dataclass(ap) and not isinstance(ap, type):
        result["analyze_params"] = dataclasses.asdict(ap)
    else:
        result["analyze_params"] = {}
    return result


def _operation_id(value: object, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"{field} must be an integer")
    return value


def h_tab_save_artifacts(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    tab_id = str(params["tab_id"])
    if not adapter.tab_control.has_tab(tab_id):
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown tab_id: {tab_id!r}")
    try:
        names = _ArtifactNames.validate_python(params["artifacts"])
    except ValidationError as error:
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"artifacts: {error}") from error
    run_operation_id = _operation_id(params["run_operation_id"], "run_operation_id")
    operation_id = _operation_id(params["operation_id"], "operation_id")
    if run_operation_id is not None:
        adapter.run_analyze_control.require_run_operation(tab_id, run_operation_id)
    if operation_id is not None:
        produced = adapter.run_analyze_control.analysis_artifacts(tab_id, operation_id)
        names = list(produced) if names is None else names
        if not set(names) <= set(produced):
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"operation {operation_id} produced only: {', '.join(produced)}",
            )
    follow_tab(adapter, tab_id, "data")
    written = adapter.save_control.save_artifacts(
        tab_id,
        names,
        comment=str(params["comment"]) if params["comment"] is not None else None,
        origin=CommandOrigin("mcp"),
    )
    snap = adapter.tab_control.get_tab_snapshot(tab_id)
    return project_save_report(written, snap.artifacts).model_dump(mode="json")
