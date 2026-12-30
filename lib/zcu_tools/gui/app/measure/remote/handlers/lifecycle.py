"""Noninteractive close policy evaluated within one GUI owner dispatch."""

from __future__ import annotations

from typing import TYPE_CHECKING

from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


def require_idle(adapter: RemoteControlAdapter, tab_id: str | None = None) -> None:
    active = [
        {"tab": op.tab, "kind": op.kind}
        for op in adapter.operation_control.active_operations()
        if tab_id is None or op.tab == tab_id
    ]
    if active:
        raise RemoteError(
            ErrorCode.PRECONDITION_FAILED,
            "Wait for active operations before closing.",
            reason="busy",
            data={"operations": active},
        )


def require_saved(adapter: RemoteControlAdapter, tab_ids: list[str]) -> None:
    unsaved = []
    descriptions = []
    for tab_id in tab_ids:
        if adapter.tab_control.get_tab_snapshot(tab_id).has_unsaved_data:
            unsaved.append({"tab": tab_id, "artifacts": ["run/measurement_data"]})
            descriptions.append(f"{tab_id}: run/measurement_data")
    if unsaved:
        raise RemoteError(
            ErrorCode.PRECONDITION_FAILED,
            f"Unsaved artifacts ({'; '.join(descriptions)}). "
            "Save them or explicitly set discard_unsaved=true.",
            reason="unsaved",
            data={"unsaved": unsaved},
        )
