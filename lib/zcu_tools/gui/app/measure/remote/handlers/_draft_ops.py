"""Shared JSON decoding for draft edits and workflow batches."""

from pydantic import ValidationError

from zcu_tools.gui.form import FormWritePath
from zcu_tools.gui.form_adapter import (
    DraftOp,
    LogicalCommand,
    LogicalEdit,
    LogicalSelection,
)
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

from ..draft_types import DRAFT_OP, DRAFT_PATH, DraftSelectOp, DraftValueOp


def decode_draft_path(raw: object) -> FormWritePath:
    """Read a JSON path array, preserving literal keys and original indexes.

    () means root. Invalid segments reject with invalid_params/form_path and
    the original request value. The Form owner checks active structure.
    """
    if isinstance(raw, list):
        try:
            return DRAFT_PATH.validate_python(tuple(raw), strict=True)
        except ValidationError as exc:
            raise _path_error(raw) from exc
    raise _path_error(raw)


def _path_error(raw: object) -> RemoteError:
    return RemoteError(
        ErrorCode.INVALID_PARAMS,
        "path must be an array of field names or integer indexes",
        reason="form_path",
        data={"form_path": raw},
    )


def _decode_op(raw: object) -> DraftOp:
    if not isinstance(raw, dict):
        raise ValueError(
            "operation requires path and exactly one of value, select, command"
        )
    path = raw.get("path")
    payload = {**raw, "path": tuple(path) if isinstance(path, list) else None}
    try:
        op = DRAFT_OP.validate_python(payload, strict=True)
    except ValidationError as exc:
        # Keep the original wire diagnostic order; the model decides admission.
        if len(raw) != 2 or "path" not in raw:
            raise ValueError(
                "operation requires path and exactly one of value, select, command"
            ) from exc
        decode_draft_path(path)
        if "value" in raw:
            raise
        raise ValueError(
            "operation requires a JSON value, string/null select, or string command"
        ) from exc
    if isinstance(op, DraftValueOp):
        return LogicalEdit(op.path, op.value)
    if isinstance(op, DraftSelectOp):
        return LogicalSelection(op.path, op.select)
    return LogicalCommand(op.path, op.command)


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
