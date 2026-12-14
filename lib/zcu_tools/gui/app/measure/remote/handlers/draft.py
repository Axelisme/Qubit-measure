"""Owner-loop handlers for measure draft RPCs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

from pydantic import ValidationError

from zcu_tools.gui.form_adapter import (
    authored_view,
    logical_errors,
    logical_paths,
    read_logical_field,
)
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

from ..draft_types import DRAFT_TARGET, TabDraftTarget, WorkflowDraftTarget
from ..form_errors import FormError, recipe_form_errors
from ..form_observation import (
    describe_draft,
    draft_read_wire,
    form_error_rows,
    observe_draft,
    project_draft_description,
)
from ._common import follow_tab
from ._draft_ops import decode_draft_ops, decode_draft_path

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


def _target(
    adapter: RemoteControlAdapter, raw: object
) -> TabDraftTarget | WorkflowDraftTarget:
    try:
        target = DRAFT_TARGET.validate_python(raw, strict=True)
    except ValidationError as exc:
        raise RemoteError(ErrorCode.INVALID_PARAMS, str(exc)) from exc
    tab_id = target["tab_id"]
    if target["kind"] == "tab":
        if not adapter.tab_control.has_tab(tab_id):
            raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown tab_id: {tab_id!r}")
        return target
    if target["kind"] == "workflow":
        if not adapter.workflow_control.has_tab(tab_id):
            raise RemoteError(
                ErrorCode.INVALID_PARAMS, f"unknown workflow tab: {tab_id!r}"
            )
        return target
    raise RemoteError(
        ErrorCode.INVALID_PARAMS, f"unsupported draft target kind: {target['kind']}"
    )


def h_draft_read(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Read a tab or workflow draft subtree (root by default) without recapture.

    Invalid addresses and paths are invalid_params; existing resource and source
    errors retain their wire codes. Only tab drafts have diagnostics.
    """
    target = _target(adapter, params["target"])
    tab_id = target["tab_id"]
    path = decode_draft_path(params["path"])
    with recipe_form_errors():
        if target["kind"] == "workflow":
            control, form = adapter.workflow_control, target["form"]
            state, env = (
                control.form_state(tab_id, form),
                control.form_env(tab_id, form),
            )
            input = state.input
            if path:
                read_logical_field(input, path, env)
            preview = state.preview(env)
            return draft_read_wire(
                path,
                authored_view(input, env),
                logical_paths(input, preview.values, env),
                logical_errors(input, preview.errors, env),
            )
        return observe_draft(adapter.cfg_lookup(tab_id), path)


def h_draft_describe(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Read local observation and one layer of a tab or workflow draft.

    The required path array may be empty for the root. Address/path/source
    failures follow draft.read; this read never edits or changes focus.
    """
    target = _target(adapter, params["target"])
    tab_id = target["tab_id"]
    path = decode_draft_path(params["path"])
    with recipe_form_errors():
        if target["kind"] == "workflow":
            control, form = adapter.workflow_control, target["form"]
            input = control.form_state(tab_id, form).input
            env = control.form_env(tab_id, form)
            field = read_logical_field(input, path, env)
            return project_draft_description(field, authored_view(input, env))
        return describe_draft(adapter.cfg_lookup(tab_id), path)


class DraftEditResult(TypedDict):
    """Whether authored input changed, and all current logical readiness errors."""

    changed: bool
    errors: list[FormError]


def h_draft_edit(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> DraftEditResult:
    """Apply ordered ops to a tab or workflow draft under holder/owner guards.

    Each operation names a logical path and one value/select/command action.
    A structural refusal preserves the draft and identifies the failing op;
    ordinary invalid values install and appear in the readiness errors. Only
    a changed experiment tab draft follows its Run pane.
    """
    target = _target(adapter, params["target"])
    tab_id = target["tab_id"]
    ops = decode_draft_ops(params["ops"])
    with recipe_form_errors():
        if target["kind"] == "workflow":
            edit = adapter.workflow_control.edit_draft(tab_id, target["form"], ops)
            changed, errors = edit.changed, edit.errors
        else:
            resource = adapter.cfg_lookup(tab_id)
            changed = resource.apply_draft_ops(ops)
            errors = resource.recipe_ready_errors()
    if changed and target["kind"] == "tab":
        follow_tab(adapter, tab_id, "run")
    return {
        "changed": changed,
        "errors": form_error_rows(errors.messages) if errors else [],
    }
