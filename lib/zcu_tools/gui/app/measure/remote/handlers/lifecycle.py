"""Noninteractive close policy evaluated within one GUI owner dispatch."""

from __future__ import annotations

from typing import TYPE_CHECKING

from zcu_tools.gui.app.measure.artifacts import has_unsaved_data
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
    unsaved = [
        tab_id
        for tab_id in tab_ids
        if has_unsaved_data(adapter.tab_control.get_tab_snapshot(tab_id).artifacts)
    ]
    if unsaved:
        raise RemoteError(
            ErrorCode.PRECONDITION_FAILED,
            f"Unsaved artifacts ({'; '.join(f'{tab}: data' for tab in unsaved)}). "
            "Save them or explicitly set discard_unsaved=true.",
            reason="unsaved",
            data={"unsaved": [{"tab": tab, "artifacts": ["data"]} for tab in unsaved]},
        )
