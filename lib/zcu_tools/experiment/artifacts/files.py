"""How each kind of Run file is written. A new kind is one more function here."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from zcu_tools.datafile import encode_labber_comment, write_labber

from .analysis_document import AnalysisDocument, encode_analysis_document
from .artifact import ArtifactFile

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from zcu_tools.resources.entry import JsonObject, SaveLayout

    from ..metadata import RunSnapshot
    from ..native_persistence import PreparedRunData


def png_file(path: Path, figure: Figure) -> ArtifactFile:
    """Write figure as it looks at each Save, at its own size and resolution."""
    return ArtifactFile(path, lambda out: figure.savefig(out, format="png"))


def json_file(path: Path, document: Callable[[], AnalysisDocument]) -> ArtifactFile:
    """Write the analysis document that document returns at each Save."""
    return ArtifactFile(
        path, lambda out: out.write_bytes(encode_analysis_document(document()))
    )


def labber_file(
    path: Path,
    prepare: Callable[[], PreparedRunData],
    *,
    snapshot: RunSnapshot,
    measured_at: datetime | None,
) -> ArtifactFile:
    """Write prepared data as a Labber log dated measured_at, or now for None."""

    def write(out: Path) -> None:
        prepared = prepare()
        write_labber(
            out,
            prepared.to_labber_container(),
            metadata=replace(
                prepared.labber_metadata,
                comment=encode_labber_comment(
                    prepared.cfg.values,
                    prepared.labber_metadata.comment,
                    snapshot=snapshot.to_labber_snapshot(),
                    measured_at=measured_at,
                ),
                creation_time=None if measured_at is None else measured_at.timestamp(),
            ),
            grouped_layout=prepared.labber_layout,
        )

    return ArtifactFile(path, write)


def data_files(
    layout: SaveLayout,
    prepare: Callable[[], PreparedRunData],
    metadata: JsonObject,
) -> tuple[ArtifactFile, ...]:
    """Write a Run's data.h5, then its Labber log if layout places one.

    prepare runs once per file at each Save, so its failure is reported on both.
    metadata is the Run's stored document; invalid metadata raises ValueError.
    """
    # Imported here: the package loads documents without persistence services.
    from ..metadata import validate_run_metadata

    native = ArtifactFile(layout.data, lambda out: prepare().save_native(out, metadata))
    if layout.labber is None:
        return (native,)
    run = validate_run_metadata(metadata)
    started = None if run.started_at is None else datetime.fromisoformat(run.started_at)
    return native, labber_file(
        layout.labber, prepare, snapshot=run.snapshot, measured_at=started
    )
