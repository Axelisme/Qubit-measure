"""Owner-loop handlers for measure draft RPCs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

from pydantic import JsonValue, TypeAdapter, ValidationError

from zcu_tools.gui.form import FormWritePath
from zcu_tools.gui.form_adapter import (
    DraftOp,
    LogicalCommand,
    LogicalEdit,
    LogicalSelection,
)
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

from ..draft_types import DRAFT_TARGET
from ..form_errors import FormError, recipe_form_errors
from ..form_observation import describe_draft, form_error_rows, observe_draft
from ._common import follow_tab

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


def _tab_target(adapter: RemoteControlAdapter, raw: object) -> str:
    try:
        target = DRAFT_TARGET.validate_python(raw, strict=True)
    except ValidationError as exc:
        raise RemoteError(ErrorCode.INVALID_PARAMS, str(exc)) from exc
    if target["kind"] != "tab":
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, f"unsupported draft target kind: {target['kind']}"
        )
    tab_id = target["tab_id"]
    if not adapter.tab_control.has_tab(tab_id):
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown tab_id: {tab_id!r}")
    return tab_id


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
    """Read target tab/path (root by default) without focus or recapture.

    Select a live tab using target.kind/tab_id. Invalid addresses and paths are
    invalid_params; existing resource and source errors retain their wire codes.
    """
    tab_id = _tab_target(adapter, params["target"])
    path = _path(params["path"])
    with recipe_form_errors():
        return observe_draft(adapter.cfg_lookup(tab_id), path)


def h_draft_describe(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Read local observation and one layer at target tab/path in one owner turn.

    The required path array may be empty for the root. Address/path/source
    failures follow draft.read; this read never edits or changes focus.
    """
    tab_id = _tab_target(adapter, params["target"])
    path = _path(params["path"])
    with recipe_form_errors():
        return describe_draft(adapter.cfg_lookup(tab_id), path)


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


def _ops(raw: object) -> list[DraftOp]:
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
    return ops


class DraftEditResult(TypedDict):
    """Whether authored input changed, and all current logical readiness errors."""

    changed: bool
    errors: list[FormError]


def h_draft_edit(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> DraftEditResult:
    """Apply ordered ops to the addressed tab once, under its holder/owner guards.

    Each operation names a logical path and one value/select/command action.
    A structural refusal preserves the draft and identifies the failing op;
    ordinary invalid values install and appear in the readiness errors. Only
    a changed draft follows the tab's Run pane.
    """
    tab_id = _tab_target(adapter, params["target"])
    ops = _ops(params["ops"])
    with recipe_form_errors():
        resource = adapter.cfg_lookup(tab_id)
        changed = resource.apply_draft_ops(ops)
        errors = resource.recipe_ready_errors()
    if changed:
        follow_tab(adapter, tab_id, "run")
    return {
        "changed": changed,
        "errors": form_error_rows(errors.messages) if errors else [],
    }
