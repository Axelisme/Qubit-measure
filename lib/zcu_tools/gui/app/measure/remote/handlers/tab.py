"""Tab remote handlers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, TypedDict

from zcu_tools.format_version import YamlValue
from zcu_tools.gui.app.measure.services.form_contracts import (
    CfgPreconditionError,
)
from zcu_tools.gui.app.measure.services.tab_form import TabFormResource
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter

from ..save_types import project_raw_data_state, project_save_snapshot
from ._common import require_tab


def h_tab_new(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    name = str(params["adapter_name"])
    if name not in adapter.ctrl.get_adapter_names():
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown adapter: {name!r}")
    tab_id = adapter.tab_control.new_tab(name)
    adapter.render_view.select_tab_pane(tab_id, None)
    return {"tab_id": tab_id}


def h_tab_open_file(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    from ..load_types import project_load_outcome

    name = str(params["adapter_name"])
    if name not in adapter.ctrl.get_adapter_names():
        raise RemoteError(ErrorCode.INVALID_PARAMS, f"unknown adapter: {name!r}")
    outcome = adapter.tab_control.open_tab_from_file(name, str(params["data_path"]))
    adapter.render_view.select_tab_pane(outcome.tab_id, None)
    return project_load_outcome(outcome)


def h_tab_close(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    tab_id = str(params["tab_id"])
    require_tab(adapter, tab_id)
    from .lifecycle import require_idle, require_saved

    require_idle(adapter, tab_id)
    if not params["discard_unsaved"]:
        require_saved(adapter, [tab_id])
    adapter.tab_control.close_tab(tab_id)
    return {"ok": True}


def h_tab_set_active(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    tab_id = str(params["tab_id"])
    require_tab(adapter, tab_id)
    adapter.tab_control.set_active_tab(tab_id)
    return {"ok": True}


def h_tab_list_all(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    del params
    running_tab_id = adapter.tab_control.get_running_tab_id()
    tabs = [
        {
            "tab_id": tid,
            "adapter_name": adapter.tab_control.get_tab_adapter_name(tid),
            "is_running": tid == running_tab_id,
        }
        for tid in adapter.tab_control.list_tab_ids()
    ]
    return {
        "tabs": tabs,
        # The visible tab. State keeps the last tab chosen while the GUI had control.
        "active_tab_id": adapter.render_view.get_view_snapshot()["active_tab_id"],
        "running_tab_id": running_tab_id,
    }


def tab_operation_state(
    adapter: RemoteControlAdapter, tab_id: str
) -> dict[str, object]:
    snap = adapter.tab_control.get_tab_snapshot(tab_id)
    interaction = snap.interaction
    # Render snapshot always fills the live fields (persist/restore form is the
    # only one that leaves them None, and it never hits the wire).
    assert interaction is not None
    assert snap.run is not None
    assert snap.analysis is not None
    assert snap.post_analysis is not None
    versions = adapter.ctrl.resources_versions()
    return {
        "tab_id": tab_id,
        "adapter_name": adapter.tab_control.get_tab_adapter_name(tab_id),
        "interaction": {
            "global_run_active": bool(interaction.global_run_active),
            "is_running": bool(interaction.is_running),
            "is_analyzing": bool(interaction.is_analyzing),
            "has_context": bool(interaction.has_context),
            "has_active_context": bool(interaction.has_active_context),
            "has_soc": adapter.ctrl.has_soc(),
        },
        **project_save_snapshot(snap.artifacts, run_id=snap.run.run_id).model_dump(
            mode="json"
        ),
        "raw_data": project_raw_data_state(
            snap.artifacts, run_id=snap.run.acquisition_run_id
        ).model_dump(mode="json"),
        # Revisions distinguish replacements even when availability and source
        # path stay unchanged. Payload arrays remain with the application owner.
        "result_state": {
            "revision": versions.get(f"tab:{tab_id}:result", 0),
            "available": snap.run.result is not None,
            "source_path": snap.run.source_path,
            "source_operation_id": snap.run.source_operation_id,
            "stop_requested": snap.run.stop_requested,
        },
        "analysis_state": {
            "source_operation_id": snap.analysis.source_operation_id,
            "revision": versions.get(f"tab:{tab_id}:analyze", 0),
            "available": snap.analysis.has_result,
            "has_figure": bool(snap.analysis.figures),
            "figure_names": list(snap.analysis.figures or ()),
            "has_writeback_draft": snap.analysis.has_writeback_draft,
        },
        "post_analysis_state": {
            "source_operation_id": snap.post_analysis.source_operation_id,
            "revision": versions.get(f"tab:{tab_id}:post_analyze", 0),
            "available": snap.post_analysis.has_result,
            "has_figure": bool(snap.post_analysis.figures),
            "figure_names": list(snap.post_analysis.figures or ()),
            "has_writeback_draft": snap.post_analysis.has_writeback_draft,
        },
    }


def h_tab_snapshot(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    # Always returns {tabs: [...]} (a single tab_id yields a one-element list);
    # no shape-switch, so callers index reply["tabs"] uniformly.
    tab_id_raw = params.get("tab_id")
    if tab_id_raw is None:
        tab_ids = adapter.tab_control.list_tab_ids()
    else:
        tab_id = str(tab_id_raw)
        require_tab(adapter, tab_id)
        tab_ids = [tab_id]
    return {"tabs": [tab_operation_state(adapter, tid) for tid in tab_ids]}


class TabParameterRead(TypedDict):
    """Requested values and module references from one current source capture.

    values maps requested logical paths to YAML values. Absent leaves are
    omitted; explicit null is retained. modules maps each requested reference
    to its existing canonical library key, or None for custom/missing entries.
    Both use the tab's fixed Open/Reset parameter/library/alias capture.
    Neither mapping refreshes the live context or operation guards.
    """

    values: dict[str, YamlValue]
    modules: dict[str, str | None]


def _parameter_query_strings(params: Mapping[str, object], name: str) -> list[str]:
    """Read a declared array, which validate_params leaves unchecked per element."""
    items = params[name]
    if not isinstance(items, list) or not all(
        isinstance(item, str) and item.strip() for item in items
    ):
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, f"{name} must contain non-empty strings"
        )
    return items


def h_tab_parameter_read(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> TabParameterRead:
    """Read paths and module_refs through fixed sources for the named tab.

    tab_id is an existing GUI tab. paths and module_refs are arrays of non-empty
    strings, with $alias.path distinct from concrete component paths. Reads
    never recapture.
    Query only these requested data.
    Missing leaves and explicit null follow TabParameterRead. Module lookup uses
    the parameter owner's role/slot resolution and library membership. Unknown
    roles, malformed paths, unavailable sources and owner I/O errors propagate.
    Without current parameter sources, only empty arrays are accepted; otherwise
    precondition_failed.
    This read does not refresh any live-context or operation observation guard.
    """
    tab_id = str(params["tab_id"])
    require_tab(adapter, tab_id)
    paths = _parameter_query_strings(params, "paths")
    module_refs = _parameter_query_strings(params, "module_refs")
    parameters = adapter.cfg_lookup(tab_id).env.parameters
    if parameters is None:
        if paths or module_refs:
            raise RemoteError(
                ErrorCode.PRECONDITION_FAILED, "Parameter sources are unavailable"
            )
        return {"values": {}, "modules": {}}
    values: dict[str, YamlValue] = {}
    for path in paths:
        result = parameters.lookup(path)
        if result.present:
            values[path] = result.value
    modules: dict[str, str | None] = {}
    module_keys = parameters.library.module_keys() if module_refs else ()
    for reference in module_refs:
        try:
            root = parameters.library_key(reference)
        except AttributeError:
            # library_key reports only unset/dangling captured module slots here.
            modules[reference] = None
        else:
            modules[reference] = root if root in module_keys else None
    return {"values": values, "modules": modules}


def _replace_sources(
    adapter: RemoteControlAdapter,
    params: Mapping[str, object],
    replace: Callable[[TabFormResource], object],
) -> Mapping[str, object]:
    """Replace the tab's sources, show its Run pane and return the new draft.

    A refused replacement becomes a remote cfg error and leaves the view alone;
    unexpected capture failures propagate to dispatch.
    """
    from ..form_errors import cfg_error_to_remote
    from ..form_observation import form_observation

    tab_id = str(params["tab_id"])
    require_tab(adapter, tab_id)
    resource = adapter.cfg_lookup(tab_id)
    try:
        replace(resource)
    except CfgPreconditionError as exc:
        raise cfg_error_to_remote(exc) from exc
    adapter.render_view.select_tab_pane(tab_id, "run")
    return dict(form_observation(resource.view()))


def h_tab_refresh_sources(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Recapture the tab's sources and keep all input."""
    return _replace_sources(adapter, params, TabFormResource.refresh_sources)


def h_tab_reset_cfg(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Recapture the tab's sources and rebuild its defaults."""
    return _replace_sources(adapter, params, TabFormResource.reset)
