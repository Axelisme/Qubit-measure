"""Tab remote method entries."""

from __future__ import annotations

from zcu_tools.gui.remote.method_spec import MethodSpec
from zcu_tools.gui.remote.param_spec import JsonType, ParamSpec

from ._params import (
    optional_string,
    required_string,
)
from ._registry import AgentMethodPolicy, RemoteMethodEntry, method_entry

METHODS: tuple[RemoteMethodEntry, ...] = (
    method_entry(
        "tab.new",
        "tab:h_tab_new",
        MethodSpec(
            10.0,
            "Create a new tab and capture current parameter/library/global aliases "
            "once. Unbound aliases may leave Form errors. Reads, edits and Run "
            "reuse this capture; Reset captures new sources. Returns {tab_id}.",
            (required_string("adapter_name", "Adapter to instantiate"),),
        ),
    ),
    method_entry(
        "tab.open_file",
        "tab:h_tab_open_file",
        MethodSpec(
            30.0,
            "Create a tab, load a result file without a SoC, and focus it. "
            "A load failure closes the new "
            "tab and restores prior focus. Returns the load outcome including "
            "tab_id, cfg_issue (null or the typed-cfg unavailability reason) "
            "and analysis_error. Form input is unchanged. Failed analysis preparation "
            "retains the loaded result and the new tab.",
            (required_string("adapter_name"), required_string("data_path")),
        ),
    ),
    method_entry(
        "tab.close",
        "tab:h_tab_close",
        MethodSpec(
            5.0,
            "Close an idle tab. All unsaved artifacts require discard_unsaved=true; "
            "busy operations cannot be discarded. Returns {ok: true}.",
            (
                required_string("tab_id"),
                ParamSpec(
                    "discard_unsaved", JsonType.BOOLEAN, required=False, default=False
                ),
            ),
        ),
        agent=AgentMethodPolicy(
            exposure="tool",
            tool_names=("tab_close",),
        ),
    ),
    method_entry(
        "tab.set_active",
        "tab:h_tab_set_active",
        MethodSpec(
            5.0,
            "Activate a tab. VIEW-ONLY: this changes which tab the user sees, NOT your "
            "operation target (you always act on an explicit tab_id). Returns {ok: true}.",
            (required_string("tab_id"),),
        ),
    ),
    method_entry(
        "tab.list_all",
        "tab:h_tab_list_all",
        MethodSpec(
            5.0,
            "List all open tabs. Returns {tabs, active_tab_id, running_tab_id}: tabs "
            "is a list of {tab_id, adapter_name, is_running} objects; active_tab_id is "
            "the tab the USER is focused on (a collaboration cue, NOT your operation "
            "target); running_tab_id is the tab currently running (or null when "
            "nothing is running).",
            readonly=True,
        ),
    ),
    method_entry(
        "tab.snapshot",
        "tab:h_tab_snapshot",
        MethodSpec(
            5.0,
            "Tab operation state. Pass tab_id to inspect existence, result and "
            "analysis revisions/availability, and all effective save paths. "
            "Result arrays are not required for this observation. Read writeback "
            "preview separately for proposal contents. The all-tabs summary is "
            "only an index.",
            (optional_string("tab_id", "Tab to inspect; omit for all tabs"),),
            readonly=True,
        ),
    ),
    method_entry(
        "tab.parameter_read",
        "tab:h_tab_parameter_read",
        MethodSpec(
            5.0,
            "Read requested paths and module_refs from the tab's fixed Open/Reset "
            "parameter capture. Reset with aliases before querying overrides. "
            "Returns {values, modules}: absent values are "
            "omitted, null is retained; each module ref maps to an existing "
            "canonical library key or null for missing slots/entries. Invalid key syntax, "
            "invalid paths, unknown roles and source failures propagate.",
            (
                required_string("tab_id"),
                ParamSpec("paths", JsonType.ARRAY, required=True),
                ParamSpec("module_refs", JsonType.ARRAY, required=True),
            ),
            readonly=True,
        ),
    ),
    method_entry(
        "tab.refresh_sources",
        "tab:h_tab_refresh_sources",
        MethodSpec(
            30.0,
            "Read connected devices before capturing sources, optionally overriding named "
            "aliases for this Refresh only. Preserve all input, expression drafts and "
            "explicit selections; return unwrapped input, logical values and errors. "
            "Overrides do not change global aliases. Busy, revoked and "
            "notification-reentrant mutations are rejected. A busy device or failed "
            "device read preserves the previous form, as does capture/factory failure. "
            "Does not reset defaults or results.",
            (
                required_string("tab_id"),
                ParamSpec(
                    "aliases",
                    JsonType.OBJECT,
                    required=False,
                    description="Single Refresh alias-name to component-name capture overrides",
                ),
            ),
        ),
    ),
    method_entry(
        "tab.reset_cfg",
        "tab:h_tab_reset_cfg",
        MethodSpec(
            30.0,
            "Read connected devices before capturing sources, optionally overriding named "
            "aliases for this Reset only, and restore fresh adapter Form defaults. "
            "Returns unwrapped input, logical values and errors. Overrides are not persisted "
            "or written to global aliases. Busy and notification-reentrant resets "
            "are rejected. A busy device or failed device read preserves the previous "
            "form. Does not clear results or save artifacts.",
            (
                required_string("tab_id"),
                ParamSpec(
                    "aliases",
                    JsonType.OBJECT,
                    required=False,
                    description="Single Reset alias-name to component-name capture overrides",
                ),
            ),
        ),
    ),
)
