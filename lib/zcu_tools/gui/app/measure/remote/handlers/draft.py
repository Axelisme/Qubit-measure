"""Owner-loop handlers for measure draft RPCs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, TypedDict

from pydantic import ValidationError

from zcu_tools.gui.app.measure.services.tab_form import TabFormResource
from zcu_tools.gui.app.measure.writeback.contracts import WritebackValueDraft
from zcu_tools.gui.form import (
    FormEnv,
    FormErrors,
    FormModel,
    FormPathError,
    FormPreview,
    FormState,
    FormWritePath,
)
from zcu_tools.gui.form_adapter import DraftOp, read_field, view
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.library_entry import ModuleEntryForm

from ..draft_types import DRAFT_TARGET
from ..form_description import DraftDescription, draft_description_wire
from ..form_errors import FormError, recipe_form_errors
from ..form_observation import (
    DraftObservation,
    describe_draft,
    draft_read_wire,
    form_error_rows,
    observe_draft,
)
from ._common import follow_tab, follow_workflow
from ._draft_ops import decode_draft_ops, decode_draft_path
from ._wire_values import context_wire_value

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


@dataclass(frozen=True)
class _WorkflowDraft:
    state: FormState[FormModel]
    env: FormEnv


type _DraftView = (
    TabFormResource | _WorkflowDraft | ModuleEntryForm | WritebackValueDraft
)


@dataclass(frozen=True)
class _DraftAccess:
    read: Callable[[], _DraftView]
    edit: Callable[[Sequence[DraftOp]], tuple[bool, FormErrors | None]]


# ADR-0068 (draft tools): resolve a shared address without changing owner guards.
def _resolve_target(adapter: RemoteControlAdapter, raw: object) -> _DraftAccess:
    try:
        target = DRAFT_TARGET.validate_python(raw, strict=True)
    except ValidationError as exc:
        raise RemoteError(ErrorCode.INVALID_PARAMS, str(exc)) from exc
    tab_id = target["tab_id"]
    if target["kind"] == "workflow":
        control, form = adapter.workflow_control, target["form"]
        if not control.has_tab(tab_id):
            raise RemoteError(
                ErrorCode.INVALID_PARAMS, f"unknown workflow tab: {tab_id!r}"
            )

        def read_workflow() -> _WorkflowDraft:
            return _WorkflowDraft(
                control.form_state(tab_id, form), control.form_env(tab_id, form)
            )

        def edit_workflow(ops: Sequence[DraftOp]) -> tuple[bool, FormErrors | None]:
            before = control.form_state(tab_id, form).input
            try:
                result = control.edit_draft(tab_id, form, ops)
            finally:
                # A refused op leaves the ops before it, so check the draft itself.
                if not control.form_state(tab_id, form).input.same_as(before):
                    follow_workflow(adapter, tab_id, form)
            return result.changed, result.errors

        return _DraftAccess(read_workflow, edit_workflow)

    if not adapter.tab_control.has_tab(tab_id):
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown tab_id: {tab_id!r}")
    if target["kind"] == "writeback":
        writeback, pane, item_id = (
            adapter.writeback_control,
            target["pane"],
            target["id"],
        )
        return _DraftAccess(
            partial(writeback.read_item_draft, tab_id, pane, item_id),
            partial(writeback.edit_item_draft, tab_id, pane, item_id),
        )

    def edit_tab(ops: Sequence[DraftOp]) -> tuple[bool, FormErrors | None]:
        resource = adapter.cfg_lookup(tab_id)
        before = resource.input
        try:
            changed = resource.apply_draft_ops(ops)
        finally:
            # A refused op leaves the ops before it, so check the draft itself.
            if not resource.input.same_as(before):
                follow_tab(adapter, tab_id, "run")
        return changed, resource.view().errors

    return _DraftAccess(partial(adapter.cfg_lookup, tab_id), edit_tab)


def _open_view(access: _DraftAccess, path: FormWritePath) -> _DraftView:
    draft = access.read()
    if isinstance(draft, WritebackValueDraft) and path:
        raise FormPathError(path, "This writeback draft has only a root path")
    return draft


def _read_form(
    draft: _WorkflowDraft | ModuleEntryForm, path: FormWritePath
) -> DraftObservation:
    state, env = draft.state, draft.env
    input = state.input
    if path:
        read_field(input, path, env)
    preview = state.preview(env)
    if isinstance(draft, ModuleEntryForm):
        result = draft.result()
        errors = result if isinstance(result, FormErrors) else None
        preview = FormPreview(preview.values, errors)
    return draft_read_wire(path, view(input, preview))


def h_draft_read(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> DraftObservation:
    """Read a draft subtree (root by default) without recapture.

    params supplies the target address and a path array. Invalid addresses and
    paths are invalid_params; existing owner and source errors retain their
    wire codes.
    """
    access = _resolve_target(adapter, params["target"])
    path = decode_draft_path(params["path"])
    with recipe_form_errors():
        draft = _open_view(access, path)
        if isinstance(draft, TabFormResource):
            return observe_draft(draft, path)
        if isinstance(draft, WritebackValueDraft):
            value = context_wire_value(draft.value)
            return {
                "path": [],
                "input": value,
                "values": [{"path": [], "value": value}],
                "errors": [],
            }
        return _read_form(draft, path)


def h_draft_describe(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> DraftDescription:
    """Read local observation and one layer of a draft in one owner turn.

    params supplies the target address and a path array (empty for the root).
    Address/path/source failures follow draft.read. This never edits or changes
    focus.
    """
    access = _resolve_target(adapter, params["target"])
    path = decode_draft_path(params["path"])
    with recipe_form_errors():
        draft = _open_view(access, path)
        if isinstance(draft, TabFormResource):
            return describe_draft(draft, path)
        if isinstance(draft, WritebackValueDraft):
            value = context_wire_value(draft.value)
            return {
                "path": [],
                "target": None,
                "children": [],
                "input_present": True,
                "input": value,
                "value": value,
                "value_status": "available",
                "errors": [],
                "selector": None,
                "source": None,
                "readonly": draft.readonly,
            }
        return draft_description_wire(read_field(draft.state.input, path, draft.env))


class DraftEditResult(TypedDict):
    """Whether authored input changed, and all current logical readiness errors."""

    changed: bool
    errors: list[FormError]


def h_draft_edit(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> DraftEditResult:
    """Apply ordered ops to the addressed draft under holder and owner guards.

    params supplies target and ops. Each operation names a logical path and one
    value/select/command action. The first refused op stops the list: the
    error identifies it and the ops before it stay in the draft. Ordinary
    invalid values install and appear in the readiness errors. A changed
    experiment tab shows its Run pane, and a changed workflow tab shows the
    edited form. Writeback drafts do not move the view.
    """
    access = _resolve_target(adapter, params["target"])
    ops = decode_draft_ops(params["ops"])
    with recipe_form_errors():
        changed, errors = access.edit(ops)
    return {
        "changed": changed,
        "errors": form_error_rows(errors.messages) if errors else [],
    }
