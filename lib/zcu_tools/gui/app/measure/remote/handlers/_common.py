"""Shared handler typing and render-view access."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal

from zcu_tools.gui.app.measure.services import TabAction
from zcu_tools.gui.app.measure.services.workflow_tab import FormKind
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.controller import RenderView

    from ..service import RemoteControlAdapter

Handler = Callable[["RemoteControlAdapter", Mapping[str, object]], Mapping[str, object]]


def require_tab_admission(
    adapter: RemoteControlAdapter, tab_id: str, action: TabAction
) -> None:
    """Reject a denied action with the guard reason before wire-specific checks.

    Call on the owner thread. Unknown tabs retain the legacy invalid_params
    envelope; every other denial uses the decision message and reason unchanged.
    This does not capture inputs, start work or reserve hardware.
    """
    decision = adapter.ctrl.admit(tab_id, action)
    if decision.allowed:
        return
    if decision.reason == "unknown_tab":
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown tab_id: {tab_id!r}")
    raise RemoteError(
        ErrorCode.PRECONDITION_FAILED, decision.message, reason=decision.reason or ""
    )


def follow_tab(
    adapter: RemoteControlAdapter,
    tab_id: str,
    pane: Literal["run", "analysis", "post_analysis", "data"] | None,
) -> None:
    """Show the command's tab and pane; headless has no view to follow.

    Call before a mutation, so that a view failure prevents it. None keeps the
    tab's current pane, for a tab the command just opened.
    """
    if adapter.render_view is not None:
        adapter.render_view.select_tab_pane(tab_id, pane)


def follow_workflow(adapter: RemoteControlAdapter, tab_id: str, form: FormKind) -> None:
    """Show the workflow draft a command just used; headless has no view to follow."""
    if adapter.render_view is not None:
        adapter.render_view.select_workflow_form(tab_id, form)


def render_view(adapter: RemoteControlAdapter) -> RenderView:
    """Return the canvas View's pure-read surface or fail in headless mode."""
    rv = adapter.render_view
    if rv is None:
        raise RemoteError(
            ErrorCode.PRECONDITION_FAILED,
            "no render view attached (headless process)",
        )
    return rv
