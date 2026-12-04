"""View remote method entries."""

from __future__ import annotations

from zcu_tools.gui.remote.method_spec import MethodSpec
from zcu_tools.gui.remote.param_spec import JsonType, ParamSpec

from ..dialogs import DialogName
from ._params import (
    optional_integer,
    optional_string,
    required_string,
)
from ._registry import AgentMethodPolicy, RemoteMethodEntry, method_entry

_DIALOG_NAME = ParamSpec(
    "name", JsonType.STRING, enum=tuple(name.value for name in DialogName)
)

METHODS: tuple[RemoteMethodEntry, ...] = (
    method_entry(
        "adapter.list",
        "view:h_adapter_list",
        MethodSpec(
            5.0, "List available adapters. Returns {adapters: [name]}.", readonly=True
        ),
    ),
    method_entry(
        "adapter.guide",
        "view:h_adapter_guide",
        MethodSpec(
            5.0,
            "Read an adapter's human-facing Markdown guide before running it. "
            "Returns {guide: {markdown, resource_dir}}, with the complete text and "
            "an absolute resource directory string or null for an undeclared guide. "
            "Images are referenced by relative paths; read them yourself from "
            "resource_dir when needed. This query does not read or attach images.",
            (required_string("adapter_name", "Adapter to introspect"),),
            readonly=True,
        ),
    ),
    method_entry(
        "app.shutdown",
        "view:h_app_shutdown",
        MethodSpec(
            5.0,
            "Gracefully close an idle GUI. Any active operation returns busy. "
            "All unsaved artifacts require discard_unsaved=true. Persist session "
            "and clean up through the normal shutdown path after this reply. "
            "Returns shutting_down and pid: the close request is accepted, not proof "
            "that cleanup has completed. A drain timeout keeps remote available and "
            "asks the local user to wait again or explicitly force close. "
            "rpc_call does not wait for process exit or send an OS kill.",
            (
                ParamSpec(
                    "discard_unsaved", JsonType.BOOLEAN, required=False, default=False
                ),
            ),
        ),
    ),
    method_entry(
        "view.snapshot",
        "view:h_view_snapshot",
        MethodSpec(
            5.0,
            "Capture view state summary",
            readonly=True,
        ),
        agent=AgentMethodPolicy(exposure="internal"),
    ),
    # ADR-0068 / ADR-0070: Qt presents named windows; both methods require holder.
    method_entry(
        "view.open_dialog",
        "view:h_open_dialog",
        MethodSpec(
            5.0,
            "Open or focus a named non-modal GUI window. Returns {name} once visible.",
            (_DIALOG_NAME,),
        ),
    ),
    method_entry(
        "view.dialog_screenshot",
        "view:h_dialog_screenshot",
        MethodSpec(
            10.0,
            "Capture an already-visible named GUI window as {name, png_b64, bytes}. "
            "Does not open or focus the window and does not write a file.",
            (_DIALOG_NAME,),
        ),
        agent=AgentMethodPolicy(exposure="tool", tool_names=("dialog_screenshot",)),
    ),
    method_entry(
        "tab.get_figure",
        "view:h_tab_get_figure",
        MethodSpec(
            10.0,
            "Get a tab pane's figure as PNG (run|analysis|post_analysis). "
            "With name and an analysis operation_id, render the committed figure "
            "on the GUI owner thread at reading resolution and return base64 PNG in png_b64. Without name, "
            "render the current view figure at a small fixed size. "
            "Optional operation_id applies only to analysis panes and rejects replaced results. "
            "Optional run_operation_id binds the run pane to its original Run. "
            "The two operation tokens are mutually exclusive.",
            (
                required_string("tab_id"),
                required_string("subtab_id", "Pane: run|analysis|post_analysis"),
                optional_string("name", "Named analysis figure from the bound result"),
                optional_integer(
                    "operation_id", "Require this analysis operation's current result"
                ),
                optional_integer(
                    "run_operation_id", "Require this Run's result for the run pane"
                ),
                optional_string(
                    "out_path",
                    "Write the unnamed view figure here instead of returning base64",
                ),
            ),
            readonly=True,
        ),
    ),
)
