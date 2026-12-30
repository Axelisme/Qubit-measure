"""Experiment-independent saved workflow trace loading and output writers."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import LabberPayload, load
from zcu_tools.experiment.artifacts import Artifact, labber_file, save_artifacts
from zcu_tools.experiment.metadata import RunSnapshot
from zcu_tools.experiment.native_persistence import (
    PreparedRunData,
    metadata_from_container,
    restore_trace,
)
from zcu_tools.experiment.run_spec import RunSpec
from zcu_tools.resources.entry import (
    SaveContext,
    SaveLayout,
    default_save_stem,
)

from .artifacts import RunManifest
from .saved_run import native_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FluxdepExportOutput:
    """One selected writer attempt: exact path, saved/failed status and diagnosis.

    format is labber; status is saved or failed.
    Only allocation failure has path=None. A writer failure retains its path.
    Saved outputs have error=None; failed outputs have a nonempty diagnostic.
    """

    format: Literal["labber"]
    path: Path | None
    status: Literal["saved", "failed"]
    error: str | None


def load_trace[R, C: ConfigBase](
    directory: Path,
    filename: str,
    spec: RunSpec[R, C],
    *,
    allow_stopped: bool = False,
) -> LabberPayload:
    """Load exactly the point-named native trace using its experiment declaration.

    The filename must stay within the invocation directory. Only complete
    acquisitions are accepted by default; allow_stopped=True also accepts stopped
    raw traces, preserving NaN values. Partial and unknown acquisitions always
    reject. Wrong experiment, disallowed completion, schema mismatch or empty
    data raises ValueError naming that file. Public native reader I/O errors
    propagate. Return the experiment's single LabberPayload in disk units with
    inner-first axes; never re-fit, interpolate or transpose the values.
    """
    path = native_path(directory, filename)
    stored = load(path)
    try:
        metadata = metadata_from_container(stored)
        completion_allowed = metadata.completion == "complete" or (
            allow_stopped and metadata.completion == "stopped"
        )
        if metadata.experiment != spec.tag or not completion_allowed:
            expected = "complete or stopped" if allow_stopped else "complete"
            raise ValueError(f"Expected {expected} {spec.tag} acquisition")
        trace = restore_trace(stored, spec=spec)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    return trace


def write_outputs(
    manifest: RunManifest,
    prepared: PreparedRunData,
    snapshot: RunSnapshot,
    *,
    database: Path | None,
    save_stem: Callable[[SaveContext], str] = default_save_stem,
) -> tuple[FluxdepExportOutput, ...]:
    """Write selected outputs independently, without ledger or run mutations.

    Non-None database requests a Labber file in its date tree, dated by the run's
    start; exporting again rewrites it. None requests no output. Science preparation and
    destination preflight belong to the caller and must precede this function.
    save_stem receives the workflow name and captured SaveContext; SaveLayout
    adds the run ID. The default joins the dotted workflow name and ordered
    roles. Invalid stems and callback errors are allocation failures.
    Allocation/writer exceptions become typed failed outputs, preserving known
    paths.
    """
    if database is None:
        return ()
    try:
        stem = save_stem(
            SaveContext(
                name=manifest.workflow,
                point=snapshot.point,
                roles=snapshot.roles,
                cfg=prepared.cfg.values,
            )
        )
        path = SaveLayout.for_run(
            database,
            stem=stem,
            run_id=manifest.identity.run_id,
            measured_at=manifest.started_at,
        ).labber
        assert path is not None  # for_run always places a Labber file
    except Exception as error:
        logger.exception("Naming the Labber output failed")
        reason = f"{type(error).__name__}: {error}"
        return (FluxdepExportOutput("labber", None, "failed", reason),)
    file = labber_file(
        path, lambda: prepared, snapshot=snapshot, measured_at=manifest.started_at
    )
    return tuple(
        FluxdepExportOutput("labber", item.path, item.status, item.error)
        for item in save_artifacts((Artifact("labber", (file,)),))
    )
