"""Run Save remote method entries."""

from __future__ import annotations

from zcu_tools.gui.remote.method_spec import MethodSpec
from zcu_tools.gui.remote.param_spec import JsonType, ParamSpec

from ._params import optional_integer, required_string, save_comment
from ._registry import AgentMethodPolicy, RemoteMethodEntry, method_entry

METHODS: tuple[RemoteMethodEntry, ...] = (
    method_entry(
        "tab.run_start",
        "run_save:h_tab_run_start",
        MethodSpec(
            5.0,
            "Start the current cfg inputs with fixed execution values. "
            "Requires an explicitly selected or newly created working point. "
            "Uses the displayed Form values and "
            "the fixed Open/Reset parameter capture. Invalid Form errors reject "
            "admission. Use wait(op=handle) for terminal "
            "status and failure or cancellation. The GUI "
            "returns an operation_id, which MCP exposes as {handle}; starting "
            "is not completion. Run completion does not save raw data; call "
            "tab.save_artifacts explicitly to save it. tab.snapshot.raw_data reports "
            "the acquisition run_id and whether its data is fully saved. "
            "After completion, read result state with "
            "rpc_call on tab.snapshot, or the run figure with rpc_call on "
            "tab.get_figure using subtab_id=run.",
            (required_string("tab_id"),),
        ),
        agent=AgentMethodPolicy(
            operation_key="tab:{tab_id}",
        ),
    ),
    method_entry(
        "tab.load_data",
        "run_save:h_tab_load_data",
        MethodSpec(
            30.0,
            "Load an exact Native 4 result file and its original history into an "
            "already-open adapter tab. The tab "
            "then has a run result and can be analyzed without a SoC connection. "
            "Form input stays unchanged. cfg_issue is null when typed cfg is "
            "available, or a readable reason when valid data loads without cfg. "
            "Read the original cfg offline with zcu_tools.datafile.read_doc(path, "
            "'cfg'); the GUI has no raw cfg inspection "
            "entry point. analysis_error "
            "reports analysis preparation failure without undoing the load; "
            "has_analyze_params is false until preparation succeeds.",
            (
                required_string("tab_id"),
                required_string("data_path", "Exact native data.h5 file to load"),
            ),
        ),
    ),
    method_entry(
        "tab.save_artifacts",
        "run_save:h_tab_save_artifacts",
        MethodSpec(
            30.0,
            "Synchronously rewrite the tab's data, analysis, figures and Labber "
            "file. artifacts limits it to the named ones, as listed in "
            "tab.snapshot.artifacts. "
            "An opened file writes only its analysis, beside that file. Returns the "
            "original Run ID, even if all outputs fail, and this attempt's complete "
            "paths/status/error; no Save handle or await. run_operation_id binds the "
            "Run source; operation_id saves only what that analysis produced.",
            (
                required_string("tab_id"),
                ParamSpec("artifacts", JsonType.JSON, required=False),
                save_comment(),
                optional_integer("run_operation_id"),
                optional_integer(
                    "operation_id", "Analysis or Post operation whose artifacts to save"
                ),
            ),
        ),
    ),
)
