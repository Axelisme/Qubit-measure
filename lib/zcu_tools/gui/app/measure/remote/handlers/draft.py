"""Owner-loop handlers for measure draft RPCs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

from pydantic import JsonValue, TypeAdapter, ValidationError

from zcu_tools.gui.form import FormErrors, FormPathError, FormWritePath
from zcu_tools.gui.form_adapter import (
    DraftOp,
    LogicalCommand,
    LogicalEdit,
    LogicalSelection,
    authored_view,
    logical_errors,
    logical_paths,
    read_logical_field,
)
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.library_entry import ModuleEntryForm

from ..draft_types import DRAFT_TARGET, DraftTarget
from ..form_errors import FormError, recipe_form_errors
from ..form_observation import (
    describe_draft,
    draft_description,
    draft_slice,
    form_error_rows,
    observe_draft,
)
from ._common import follow_tab
from ._wire_values import context_wire_value

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


def _target(adapter: RemoteControlAdapter, raw: object) -> DraftTarget:
    try:
        target = DRAFT_TARGET.validate_python(raw, strict=True)
    except ValidationError as exc:
        raise RemoteError(ErrorCode.INVALID_PARAMS, str(exc)) from exc
    if target["kind"] not in ("tab", "writeback"):
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, f"unsupported draft target kind: {target['kind']}"
        )
    tab_id = target["tab_id"]
    if not adapter.tab_control.has_tab(tab_id):
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown tab_id: {tab_id!r}")
    return target


def _path(raw: object) -> FormWritePath:
    if isinstance(raw, list):
        path: list[str | int] = []
        for part in raw:
            if not isinstance(part, str) and type(part) is not int:
                break
            path.append(part)
        else:
            return tuple(path)
    raise RemoteError(
        ErrorCode.INVALID_PARAMS,
        "path must be an array of field names or integer indexes",
        reason="form_path",
        data={"form_path": raw},
    )


def h_draft_read(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Read target/path (root by default) without focus or recapture.

    Invalid addresses and paths are invalid_params; resource and source errors
    retain their wire codes. Only tab cfg replies include diagnostics.
    """
    target = _target(adapter, params["target"])
    path = _path(params["path"])
    with recipe_form_errors():
        if target["kind"] == "writeback":
            form = adapter.writeback_control.read_item_draft(
                target["tab_id"], target["pane"], target["id"]
            )
            if not isinstance(form, ModuleEntryForm):
                if path:
                    raise FormPathError(
                        path, "This writeback draft has only a root path"
                    )
                value = context_wire_value(form.value)
                return {
                    "path": [],
                    "input": value,
                    "values": [{"path": [], "value": value}],
                    "errors": [],
                }
            input = form.state.input
            if path:
                read_logical_field(input, path, form.env)
            preview = form.state.preview(form.env)
            result = form.result()
            errors = result if isinstance(result, FormErrors) else None
            return draft_slice(
                path,
                authored_view(input, form.env),
                logical_paths(input, preview.values, form.env),
                logical_errors(input, errors, form.env),
            )
        return observe_draft(adapter.cfg_lookup(target["tab_id"]), path)


def h_draft_describe(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Read local observation and one layer at target/path in one owner turn.

    The required path array may be empty for the root. Address/path/source
    failures follow draft.read; this read never edits or changes focus.
    """
    target = _target(adapter, params["target"])
    path = _path(params["path"])
    with recipe_form_errors():
        if target["kind"] == "writeback":
            form = adapter.writeback_control.read_item_draft(
                target["tab_id"], target["pane"], target["id"]
            )
            if not isinstance(form, ModuleEntryForm):
                if path:
                    raise FormPathError(
                        path, "This writeback draft has only a root path"
                    )
                value = context_wire_value(form.value)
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
                    "readonly": form.readonly,
                }
            input = form.state.input
            return draft_description(
                read_logical_field(input, path, form.env),
                authored_view(input, form.env),
            )
        return describe_draft(adapter.cfg_lookup(target["tab_id"]), path)


_JSON = TypeAdapter(JsonValue)


def _decode_op(raw: object) -> DraftOp:
    if not isinstance(raw, dict) or len(raw) != 2 or "path" not in raw:
        raise ValueError(
            "operation requires path and exactly one of value, select, command"
        )
    path = _path(raw["path"])
    if "value" in raw:
        return LogicalEdit(path, _JSON.validate_python(raw["value"], strict=True))
    if "select" in raw and (raw["select"] is None or isinstance(raw["select"], str)):
        return LogicalSelection(path, raw["select"])
    if "command" in raw and isinstance(raw["command"], str):
        return LogicalCommand(path, raw["command"])
    raise ValueError(
        "operation requires a JSON value, string/null select, or string command"
    )


def decode_draft_ops(raw: object) -> tuple[DraftOp, ...]:
    """Decode an ordered JSON ops array or raise indexed invalid_params errors."""
    if not isinstance(raw, list):
        raise RemoteError(ErrorCode.INVALID_PARAMS, "ops must be an array")
    ops: list[DraftOp] = []
    for index, item in enumerate(raw):
        try:
            ops.append(_decode_op(item))
        except (RemoteError, ValueError) as exc:
            path = item.get("path") if isinstance(item, dict) else None
            data: dict[str, object] = {"edit_index": index, "path": path}
            reason = "form_structure"
            if isinstance(exc, RemoteError):
                reason = "form_path"
                data["form_path"] = path
            raise RemoteError(
                ErrorCode.INVALID_PARAMS,
                f"ops[{index}] at {path!r}: {exc}",
                reason=reason,
                data=data,
            ) from exc
    return tuple(ops)


class DraftEditResult(TypedDict):
    """Whether authored input changed, and all current logical readiness errors."""

    changed: bool
    errors: list[FormError]


def h_draft_edit(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> DraftEditResult:
    """Apply ordered ops to the addressed draft once, under its holder/owner guards.

    Each operation names a logical path and one value/select/command action.
    A structural refusal preserves the draft and identifies the failing op;
    ordinary invalid values install and appear in the readiness errors. Only
    a changed draft follows the tab's Run pane.
    """
    target = _target(adapter, params["target"])
    ops = decode_draft_ops(params["ops"])
    tab_id = target["tab_id"]
    with recipe_form_errors():
        if target["kind"] == "writeback":
            changed, errors = adapter.writeback_control.edit_item_draft(
                tab_id, target["pane"], target["id"], ops
            )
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
