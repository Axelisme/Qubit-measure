"""GUI-side wire projection for one active interactive analysis session."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from matplotlib.figure import Figure

from zcu_tools.gui.app.measure.figure_export import render_figure_reading_png
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.interactive import PluginDefinition
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.remote.param_spec import build_input_schema, validate_params

from ._common import follow_tab

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


def _decode_payload(
    payload: object, plugin: PluginDefinition[Any, Any]
) -> tuple[str, dict[str, object]] | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise RemoteError(ErrorCode.INVALID_PARAMS, "payload must be an object")
    if set(payload) - {"command", "args"}:
        raise RemoteError(ErrorCode.INVALID_PARAMS, "unknown interactive payload keys")
    name = payload.get("command")
    if not isinstance(name, str) or not name:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, "payload.command must be a non-empty string"
        )
    args = payload.get("args", {})
    if not isinstance(args, dict):
        raise RemoteError(ErrorCode.INVALID_PARAMS, "payload.args must be an object")
    if name == "done":
        if args:
            raise RemoteError(ErrorCode.INVALID_PARAMS, "done takes no args")
        return name, {}
    command = next((item for item in plugin.commands if item.name == name), None)
    if command is None:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, f"unknown interactive command {name!r}"
        )
    unexpected = set(args) - {spec.name for spec in command.params}
    if unexpected:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS,
            f"unknown args for {name!r}: {sorted(unexpected)}",
        )
    return name, validate_params(command.params, args)


def _project(
    plugin: PluginDefinition[Any, Any],
    state: object,
    figure: Figure | None,
    *,
    preview_active: bool,
    include_figure: bool,
) -> dict[str, object]:
    image = None
    if include_figure and figure is not None:
        png = render_figure_reading_png(figure)
        image = {"png_b64": base64.b64encode(png).decode("ascii"), "bytes": len(png)}
    commands = [
        {"name": item.name, "params": build_input_schema(item.params)}
        for item in plugin.commands
    ]
    commands.append({"name": "done", "params": build_input_schema(())})
    return {
        "plugin": plugin.plugin_id,
        "info": dict(plugin.info()),
        "state": state,
        "commands": commands,
        "figure": image,
        "preview_active": preview_active,
    }


def h_tab_interact(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Dispatch on the owner loop with best-effort, last-commit-wins semantics."""
    # tolerated(cast): tab.interact ParamSpec requires a string; Mapping values remain object.
    tab_id = cast(str, params["tab_id"])
    # tolerated(cast): ParamSpec validates BOOLEAN with default True; Mapping erases that type.
    include_figure = cast(bool, params.get("include_figure", True))
    control = adapter.run_analyze_control
    if not control.has_tab(tab_id):
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown tab_id: {tab_id!r}")
    active = control.get_interactive(tab_id)
    if active is None:
        raise FailedPreconditionError(
            f"tab {tab_id!r} has no active interactive analysis"
        )
    operation_id = control.get_interactive_operation(tab_id)
    if operation_id is None:
        raise RuntimeError("active interactive analysis has no operation token")
    plugin, session = active.plugin, active.session
    decoded = _decode_payload(params.get("payload"), plugin)
    if decoded is not None:
        follow_tab(adapter, tab_id, "analysis")
        name, args = decoded
        if name == "done":
            prior_result = control.get_tab_analyze_result(tab_id)
            state = plugin.project_state(session.snapshot())
            # The facet discards the local preview before finishing from state.
            control.finish_interactive(tab_id)
            result = control.get_tab_analyze_result(tab_id)
            figures = None
            if result is not prior_result:
                pane = control.get_tab_snapshot(tab_id).analysis
                if pane is None:
                    raise RuntimeError("Finished interactive analysis has no pane")
                figures = pane.figures
            # A newly committed pane starts with its first registered figure.
            # The disposable interactive preview is never an output artifact.
            figure = next(iter(figures.values()), None) if figures else None
            return {
                **_project(
                    plugin,
                    state,
                    figure,
                    preview_active=False,
                    include_figure=include_figure,
                ),
                "operation_id": operation_id,
            }
        plugin.execute_command(session, name, args)
        if adapter.render_view is not None:
            adapter.render_view.present_committed_interactive_frame(tab_id)
    state = plugin.project_state(session.snapshot())
    presentation = (
        adapter.render_view.interactive_presentation(tab_id)
        if adapter.render_view is not None
        else None
    )
    figure, preview_active = presentation if presentation is not None else (None, False)
    return {
        **_project(
            plugin,
            state,
            figure,
            preview_active=preview_active,
            include_figure=include_figure,
        ),
        "operation_id": operation_id,
    }
