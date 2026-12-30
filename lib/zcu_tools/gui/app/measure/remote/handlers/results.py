"""Readonly saved-result queries through the same facade as the browser."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Mapping
from typing import TYPE_CHECKING

from zcu_tools.gui.app.measure.services.results_index import entry_of_run_key
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError

from ..results_types import (
    MAX_LISTED_RUNS,
    ResultsFigureReply,
    ResultsListReply,
    project_result_run,
)

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


def h_results_list(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> ResultsListReply:
    """List the newest saved runs that match every given filter.

    Each call scans Database for native saved runs, only below entry if given; no
    opened entry or point is needed and the session does not change. A limit outside
    1 to MAX_LISTED_RUNS or an unsafe entry name returns invalid_params. Top-level
    issues name unenumerable Database paths; each run's issues report failures
    reading its own files.
    """
    entry, limit = params["entry"], params["limit"]
    experiment, search = params["experiment"], params["search"]
    if (
        not isinstance(entry, str | None)
        or not isinstance(experiment, str)
        or not isinstance(search, str)
        or not isinstance(limit, int)
    ):
        raise TypeError("Invalid validated results.list request")
    if not 1 <= limit <= MAX_LISTED_RUNS:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, f"limit must be 1 to {MAX_LISTED_RUNS}: {limit}"
        )
    try:
        index = adapter.ctrl.query_results(entry)
    except ValueError as exc:
        raise RemoteError(ErrorCode.INVALID_PARAMS, str(exc)) from exc
    name = experiment.casefold().strip()
    matching = [
        run
        for run in index.runs
        if name in (run.experiment or "").casefold() and run.matches_search(search)
    ]
    # A run_id starts with its UTC start time, so its order is the time order.
    matching.sort(key=lambda run: run.run_id or "", reverse=True)
    return {
        "total": len(matching),
        "runs": [project_result_run(run) for run in matching[:limit]],
        "issues": [
            {"entry": issue.entry, "path": str(issue.path), "reason": issue.reason}
            for issue in index.issues
        ],
    }


def h_results_figure(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> ResultsFigureReply:
    """Read unchanged PNG bytes using list's run_key and exact figure filename.

    Unknown keys/selectors return invalid_params with unknown_result_run or
    unknown_result_figure. Each call rescans that run's entry; I/O and escaping-path errors
    propagate to shared dispatch. No rendering, analysis, writes or retries.
    """
    key, figure = params["run_key"], params["figure"]
    if not isinstance(key, str) or not isinstance(figure, str):
        raise TypeError("Invalid validated results.figure request")
    try:
        index = adapter.ctrl.query_results(entry_of_run_key(key))
        index.get_run(key)
    except KeyError as exc:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, str(exc), reason="unknown_result_run"
        ) from exc
    try:
        png = index.read_figure(key, figure)
    except KeyError as exc:
        raise RemoteError(
            ErrorCode.INVALID_PARAMS, str(exc), reason="unknown_result_figure"
        ) from exc
    return {"mime_type": "image/png", "png_b64": b64encode(png).decode("ascii")}
