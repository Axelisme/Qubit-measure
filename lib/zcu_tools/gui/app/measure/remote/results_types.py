"""Saved-result wire projections; filesystem queries stay with ResultsIndex."""

from typing import Literal, TypedDict

from zcu_tools.gui.app.measure.services.results_index import ResultRun
from zcu_tools.resources.entry.aliases import AliasValue

DEFAULT_LISTED_RUNS = 20
MAX_LISTED_RUNS = 50


class ResultRunReply(TypedDict):
    """One saved run, with identity/diagnostic semantics from ResultRun.

    key is an opaque project-local selector. entry names the Database entry.
    run_id, experiment, point, roles and at come from data.h5 metadata. at is
    the recorded start time. Unknown fields are null (roles is empty), and a
    null point can also mean a global run. Role values are component names or
    ordered name lists.
    run_path, data_path and analysis_paths are exact absolute paths; data_path is
    null without data.h5. figures lists exact filenames accepted by
    results.figure; the files are in run_path/figures. issues lists read failures.
    No full documents or arrays are included.
    """

    key: str
    entry: str
    run_id: str | None
    experiment: str | None
    point: str | None
    roles: dict[str, AliasValue]
    at: str | None
    run_path: str
    data_path: str | None
    figures: list[str]
    analysis_paths: list[str]
    issues: list[str]


class ResultItemIssueReply(TypedDict):
    """An unreadable data-root or Database item, without inventing a run identity.

    entry names the Database entry, or null for a data root. path is the absolute
    location that could not be indexed. reason contains its read/path error.
    """

    entry: str | None
    path: str
    reason: str


class ResultsListReply(TypedDict):
    """Newest matching runs and how many match.

    total counts all matching runs, so it exceeds len(runs) when the limit cut the
    list. runs is ordered by run_id, newest first, then runs without a run_id.
    issues lists unenumerable items of the scanned entries, whatever the limit.
    """

    total: int
    runs: list[ResultRunReply]
    issues: list[ResultItemIssueReply]


class ResultsFigureReply(TypedDict):
    """mime_type is image/png; png_b64 encodes the saved file's unchanged bytes."""

    mime_type: Literal["image/png"]
    png_b64: str


def project_result_run(run: ResultRun) -> ResultRunReply:
    """Project an indexed run to JSON carriers, without further reads or writes."""
    return {
        "key": run.key,
        "entry": run.entry,
        "run_id": run.run_id,
        "experiment": run.experiment,
        "point": run.point,
        "roles": dict(run.roles),
        "at": None if run.at is None else run.at.isoformat(),
        "run_path": str(run.run_path),
        "data_path": str(run.data_path) if run.data_path is not None else None,
        "figures": [path.name for path in run.figure_paths],
        "analysis_paths": [str(path) for path in run.analysis_paths],
        "issues": list(run.issues),
    }
