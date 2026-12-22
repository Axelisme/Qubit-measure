"""Saved-result methods exposed through the live catalog, not fixed MCP tools."""

from zcu_tools.gui.remote.method_spec import MethodSpec
from zcu_tools.gui.remote.param_spec import JsonType, ParamSpec

from ..results_types import DEFAULT_LISTED_RUNS, MAX_LISTED_RUNS
from ._params import optional_string, required_string
from ._registry import RemoteMethodEntry, method_entry

METHODS: tuple[RemoteMethodEntry, ...] = (
    method_entry(
        "results.list",
        "results:h_results_list",
        MethodSpec(
            30.0,
            "List the newest saved Database runs under the current project root as "
            "{total, runs: [...], issues: [{entry, path, reason}, ...]}. "
            "Filters combine; total counts every matching run, so total above the "
            "number of runs means the list was cut: narrow the filters, there is no "
            "paging. Order is run_id, newest first, then runs without a run_id. "
            "Each row includes opaque key, entry, run_id/experiment/point/roles and "
            "start time (at) from data.h5 metadata, exact run_path/data_path/"
            "analysis_paths, figures (filenames in run_path/figures, also the "
            "results.figure selectors) and issues. Unknown identity stays null (roles "
            "empty). Top-level issues identify unenumerable items of the scanned "
            "entries; entry is null for the Database root. Escaping items are not "
            "followed. No opened entry or selected point required. Each call scans "
            "disk without creating files or locks, or changing session state. "
            "No full cfg/analysis documents or arrays.",
            (
                optional_string(
                    "entry",
                    "Exact Database entry name; scans only that entry. An absent "
                    "entry has no runs. Omit for all entries.",
                ),
                ParamSpec(
                    "experiment",
                    JsonType.STRING,
                    required=False,
                    default="",
                    description="Text within the experiment name, ignoring case.",
                ),
                ParamSpec(
                    "search",
                    JsonType.STRING,
                    required=False,
                    default="",
                    description="Text within the run's identity, roles, cfg or "
                    "analysis, ignoring case. Short words such as t1 also match cfg "
                    "text; use experiment for a kind of measurement.",
                ),
                ParamSpec(
                    "limit",
                    JsonType.INTEGER,
                    required=False,
                    default=DEFAULT_LISTED_RUNS,
                    description=f"Most runs to return, {DEFAULT_LISTED_RUNS} if omitted; "
                    "values outside the range are invalid_params.",
                    minimum=1,
                    maximum=MAX_LISTED_RUNS,
                ),
            ),
            readonly=True,
        ),
    ),
    method_entry(
        "results.figure",
        "results:h_results_figure",
        MethodSpec(
            30.0,
            "Read a saved PNG as {mime_type: 'image/png', png_b64: '...'}. "
            "Use results.list selectors, never arbitrary paths. Fresh disk snapshot "
            "on every call; files may change or disappear between calls. "
            "Unknown run/figure returns invalid_params with unknown_result_run/"
            "unknown_result_figure. I/O and escaping-path failures retain structured "
            "dispatch errors. No rendering, analysis, writes or retry.",
            (
                required_string("run_key", "Opaque key returned by results.list."),
                required_string("figure", "Exact member of the run's figures list."),
            ),
            readonly=True,
        ),
    ),
)
