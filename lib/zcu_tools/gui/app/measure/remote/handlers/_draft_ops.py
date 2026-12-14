"""Shared JSON decoding for draft edits and workflow batches."""

from pydantic import JsonValue, TypeAdapter

from zcu_tools.gui.form import FormWritePath
from zcu_tools.gui.form_adapter import (
    DraftOp,
    LogicalCommand,
    LogicalEdit,
    LogicalSelection,
)
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError


def decode_draft_path(raw: object) -> FormWritePath:
    """Read a JSON path array, preserving literal keys and original indexes.

    () means root. Invalid segments reject with invalid_params/form_path and
    the original request value. The Form owner checks active structure.
    """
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


_JSON = TypeAdapter(JsonValue)


def _decode_op(raw: object) -> DraftOp:
    if not isinstance(raw, dict) or len(raw) != 2 or "path" not in raw:
        raise ValueError(
            "operation requires path and exactly one of value, select, command"
        )
    path = decode_draft_path(raw["path"])
    if "value" in raw:
        return LogicalEdit(path, _JSON.validate_python(raw["value"], strict=True))
    if "select" in raw and (raw["select"] is None or isinstance(raw["select"], str)):
        return LogicalSelection(path, raw["select"])
    if "command" in raw and isinstance(raw["command"], str):
        return LogicalCommand(path, raw["command"])
    raise ValueError(
        "operation requires a JSON value, string/null select, or string command"
    )


def decode_draft_ops(raw: object) -> list[DraftOp]:
    """Decode ordered JSON path/value, path/select or path/command operations.

    Each object must contain exactly one action and a logical path array.
    Malformed input raises invalid_params, with the original path and index
    for individual operations. Field validity belongs to the Form owner.
    """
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
