"""Writeback remote handlers — pane-qualified with destination projection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Final, NotRequired, TypedDict, cast

from pydantic import TypeAdapter, ValidationError

from zcu_tools.gui.app.measure.adapter import AnalysisMode
from zcu_tools.gui.app.measure.services import TabAction
from zcu_tools.gui.app.measure.writeback import (
    ArbAssetWriteback,
    ModuleWriteback,
    PaneWrite,
    ParameterWriteback,
    WritebackEdit,
    WritebackItem,
    WritebackPane,
    WritebackValues,
    writeback_kind,
)
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.library_entry import LibraryEntryInvalid

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter

from ..form_errors import recipe_form_errors
from ..form_observation import entry_invalid_to_remote
from ._common import follow_tab, require_tab_admission
from ._draft_ops import decode_draft_ops
from ._wire_values import coerce_wire_value, context_wire_value

_VALID_WRITEBACK_SUBTABS: Final = ("analysis", "post_analysis")


class _PaneWriteInput(TypedDict):
    subtab_id: WritebackPane
    ids: tuple[str, ...]
    edits: NotRequired[list[object]]


def _destination_context(adapter: RemoteControlAdapter) -> dict[str, object]:
    """Current active SessionEnv projection (destination at reply time).

    Does not compare or store source identity; draft source is opaque.
    """
    ctx = adapter.ctrl.get_session_env()
    target = None if ctx.parameters is None else ctx.parameters.target
    return {
        "entry_name": None if target is None else target.entry_name,
        "point": None if target is None else target.point,
    }


def _writeback_wire_value(value: object) -> object:
    try:
        return context_wire_value(value)
    except (TypeError, ValueError, RecursionError) as exc:
        raise RemoteError(
            ErrorCode.PRECONDITION_FAILED,
            f"cannot fully project writeback value: {exc}",
            reason="unserializable_context",
        ) from exc


def _writeback_item_wire(
    item: WritebackItem, values: WritebackValues
) -> dict[str, object]:
    base: dict[str, object] = {
        "id": item.session_id,
        "target_name": item.target_name,
        "description": item.description,
        "selected": bool(item.selected),
        "kind": writeback_kind(item),
    }
    if item.element is not None:
        base["element"] = item.element.copy()
    if isinstance(item, ParameterWriteback):
        base["create_kind"] = item.create_kind
    elif isinstance(item, ArbAssetWriteback) and values.warning is not None:
        base["warning"] = values.warning
    elif isinstance(item, ModuleWriteback) and item.role_id is not None:
        base["role_id"] = item.role_id
    return base


def h_tab_writeback_preview(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Pure read of a pane's persistent writeback draft (not a dry-run).

    Requires (tab_id, subtab_id) with closed values analysis|post_analysis.
    Each item includes the draft-owned captured actual_path and existing
    stderr (working units, or None), and the adapter's note (plain text or None).
    selected reflects current manual selection, initially the proposal's bool.
    destination_context is the active context
    at reply time, not the draft's captured destination.
    """
    tab_id = str(params["tab_id"])
    subtab_id = str(params["subtab_id"])
    if subtab_id not in _VALID_WRITEBACK_SUBTABS:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS,
            f"invalid subtab_id {subtab_id!r}; expected one of {sorted(_VALID_WRITEBACK_SUBTABS)}",
        )
    if not adapter.writeback_control.has_tab(tab_id):
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown tab_id: {tab_id!r}")
    # tolerated(cast): ParamSpec validates optional INTEGER; Mapping retains object values.
    operation_id = cast(int | None, params.get("operation_id"))
    if operation_id is not None:
        adapter.run_analyze_control.require_analysis_operation(
            tab_id, subtab_id, operation_id
        )
    snap = adapter.tab_control.get_tab_snapshot(tab_id)
    if snap.capabilities is None:
        raise RemoteError(ErrorCode.INTERNAL, "snapshot has no capabilities")
    if subtab_id == "analysis":
        if snap.capabilities.analysis is AnalysisMode.NONE:
            raise RemoteError(
                ErrorCode.PRECONDITION_FAILED,
                f"tab {tab_id!r} does not support analysis",
            )
        pane = snap.analysis
    else:
        if not snap.capabilities.post_analysis:
            raise RemoteError(
                ErrorCode.PRECONDITION_FAILED,
                f"tab {tab_id!r} does not support post_analysis",
            )
        pane = snap.post_analysis
    if pane is None:
        raise RemoteError(ErrorCode.INTERNAL, "snapshot has no requested pane")
    try:
        values = (
            adapter.writeback_control.get_writeback_values_for_pane(
                tab_id, "analysis" if subtab_id == "analysis" else "post_analysis"
            )
            if pane.has_writeback_draft
            else {}
        )
    except LibraryEntryInvalid as exc:
        raise entry_invalid_to_remote(exc) from exc
    return {
        "has_draft": pane.has_writeback_draft,
        "items": [
            {
                **_writeback_item_wire(item, values[item.session_id]),
                "actual_path": values[item.session_id].actual_path,
                "stderr": item.stderr,
                "note": item.note,
                "current": _writeback_wire_value(values[item.session_id].current),
                "proposed": _writeback_wire_value(values[item.session_id].proposed),
            }
            for item in pane.writeback_items
        ],
        "destination_context": _destination_context(adapter),
        **(
            {"unavailable_reasons": list(pane.unavailable_reasons)}
            if pane.unavailable_reasons
            else {}
        ),
    }


def _batch_change(raw: object) -> WritebackEdit:
    if not isinstance(raw, dict) or set(raw) - {"id", "target", "value", "edits"}:
        raise RemoteError(ErrorCode.INVALID_PARAMS, "invalid writeback item fields")
    session_id = raw.get("id")
    if not isinstance(session_id, str) or not session_id:
        raise RemoteError(ErrorCode.INVALID_PARAMS, "id must be a nonempty string")
    target = raw.get("target")
    if "target" in raw and (not isinstance(target, str) or not target):
        raise RemoteError(ErrorCode.INVALID_PARAMS, "target must be a nonempty string")
    if "value" in raw and "edits" in raw:
        raise RemoteError(ErrorCode.INVALID_PARAMS, "value and edits are exclusive")
    change = WritebackEdit(
        session_id,
        target_name=target,
        edits=tuple(decode_draft_ops(raw["edits"])) if "edits" in raw else None,
    )
    if "value" in raw:
        try:
            value = coerce_wire_value(raw["value"])
        except (ValueError, OverflowError) as exc:
            raise RemoteError(ErrorCode.INVALID_PARAMS, str(exc)) from exc
        change = replace(change, proposed_value=value)
    return change


def h_tab_writeback_apply(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Write the chosen items once and report what was confirmed.

    Choose by names within subtab_id, or by stages of draft item IDs with
    optional edits. A refusal before the first write is an error; a later
    failure is a failed reply that still lists the confirmed items.
    """
    tab_id = str(params["tab_id"])
    try:
        stages = TypeAdapter(tuple[_PaneWriteInput, ...] | None).validate_python(
            params.get("stages")
        )
        names = TypeAdapter(list[str] | None).validate_python(params.get("names"))
        pane = TypeAdapter(WritebackPane | None).validate_python(
            params.get("subtab_id")
        )
    except ValidationError as exc:
        raise RemoteError(ErrorCode.INVALID_PARAMS, str(exc)) from exc
    if stages is not None and (names is not None or pane is not None):
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, "stages excludes names and subtab_id"
        )
    require_tab_admission(adapter, tab_id, TabAction.WRITEBACK)
    control = adapter.writeback_control
    if stages is None:
        writes = control.named_writes(tab_id, pane, names)
    else:
        writes = tuple(
            PaneWrite(
                stage["subtab_id"],
                stage["ids"],
                tuple(_batch_change(item) for item in stage.get("edits", ())),
            )
            for stage in stages
        )
    if writes:
        follow_tab(adapter, tab_id, writes[-1].pane)
    try:
        with recipe_form_errors():
            result = control.submit_writeback(tab_id, writes)
    except LibraryEntryInvalid as exc:
        raise entry_invalid_to_remote(exc) from exc
    return {
        "status": "completed" if result.error is None else "failed",
        "items": [_writeback_wire_value(asdict(item)) for item in result.items],
        "error": result.error,
    }
