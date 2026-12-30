"""Shared handler typing and tab admission."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from zcu_tools.gui.app.measure.services import TabAction
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter

Handler = Callable[["RemoteControlAdapter", Mapping[str, object]], Mapping[str, object]]


def unknown_tab(tab_id: str) -> RemoteError:
    """Return the invalid_params/unknown_tab refusal for the caller to raise."""
    return RemoteError(
        ErrorCode.INVALID_PARAMS, f"Unknown tab: {tab_id!r}", reason="unknown_tab"
    )


def require_tab(adapter: RemoteControlAdapter, tab_id: str) -> None:
    """Refuse an unknown experiment tab with invalid_params/unknown_tab."""
    if not adapter.tab_control.has_tab(tab_id):
        raise unknown_tab(tab_id)


def require_tab_admission(
    adapter: RemoteControlAdapter, tab_id: str, action: TabAction
) -> None:
    """Reject a denied action with the guard's message and reason.

    Call on the owner thread, before wire-specific checks. An unknown tab is
    invalid_params, every other denial precondition_failed. This does not
    capture inputs, start work or reserve hardware.
    """
    decision = adapter.ctrl.admit(tab_id, action)
    if decision.allowed:
        return
    unknown = decision.reason == "unknown_tab"
    raise RemoteError(
        ErrorCode.INVALID_PARAMS if unknown else ErrorCode.PRECONDITION_FAILED,
        decision.message,
        reason=decision.reason or "",
    )
