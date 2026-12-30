"""Structured native save projection shared by GUI remote and MCP captures.

The GUI owns output identity, formats, destinations and success. These models
only carry that projection across the wire; they never plan paths or stat files.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from zcu_tools.gui.app.measure.artifacts import ArtifactSnapshot, SaveStatus

if TYPE_CHECKING:
    from zcu_tools.experiment.artifacts import SaveReport


ArtifactStatusWire = Literal["Not saved", "Saved", "Partially saved", "Unsaved changes"]
STATUS_WIRE: Mapping[SaveStatus, ArtifactStatusWire] = {
    SaveStatus.NOT_SAVED: "Not saved",
    SaveStatus.SAVED: "Saved",
    SaveStatus.PARTIALLY_SAVED: "Partially saved",
    SaveStatus.UNSAVED_CHANGES: "Unsaved changes",
}


class SaveOutputWire(BaseModel):
    """One owner destination in the latest attempt.

    path is an absolute local file path.
    status is reserved before an attempt, then saved or failed. error is the
    owner diagnostic for failed outputs and None otherwise.
    """

    model_config = ConfigDict(frozen=True)
    path: str
    status: Literal["reserved", "saved", "failed"]
    error: str | None = None


class SaveArtifactWire(BaseModel):
    """One whole artifact with every file.

    status is the GUI aggregate for the latest report or dirty annotation.
    files keeps the artifact's order. Failed files keep their place.
    """

    model_config = ConfigDict(frozen=True)
    status: ArtifactStatusWire
    files: list[SaveOutputWire]


class RawDataStateWire(BaseModel):
    """Current native raw evidence, independent of analysis artifact persistence.

    run_id is the fixed Run/Load metadata identity, including before saving.
    saved is true when the data artifact is fully Saved, or for an opened file.
    It does not stat files or treat saved analysis outputs as saved raw data.
    """

    model_config = ConfigDict(frozen=True)
    run_id: str | None
    saved: bool


def project_raw_data_state(
    artifacts: tuple[ArtifactSnapshot, ...], *, run_id: str | None
) -> RawDataStateWire:
    """Project the Run's raw status without saving or inferring output success.

    artifacts is the tab's current list; run_id is the Run/Load
    metadata identity, not the confirmed identity from a previous Save reply.
    """
    # An opened file has no data artifact: its data is already on disk.
    saved = run_id is not None and all(
        artifact.status is SaveStatus.SAVED
        for artifact in artifacts
        if artifact.name == "data"
    )
    return RawDataStateWire(run_id=run_id, saved=saved)


class SaveSnapshotWire(BaseModel):
    """Detached owning save evidence, not a second persistence policy.

    Snapshot reads expose a confirmed run_id only after a persistent output
    succeeds; before that it is None. Save replies expose the attempted Run's
    identity even when every output fails. artifacts maps artifact names to their
    files. An empty map means there is nothing to save. Output status, not run_id,
    establishes Save success.
    """

    model_config = ConfigDict(frozen=True)
    run_id: str | None = None
    artifacts: dict[str, SaveArtifactWire] = Field(default_factory=dict)


def project_save_snapshot(
    artifacts: tuple[ArtifactSnapshot, ...], *, run_id: str | None
) -> SaveSnapshotWire:
    """Encode committed artifacts without mutation, I/O or path planning.

    artifacts comes from TabSnapshot.artifacts, and run_id from its Run pane.
    Every output retains its status/error and producer order. No output
    success is inferred from a reservation or a previously saved destination.
    """
    named = {
        artifact.name: SaveArtifactWire(
            status=STATUS_WIRE[artifact.status],
            files=[
                SaveOutputWire(
                    path=str(file.path), status=file.status, error=file.error
                )
                for file in artifact.files
            ],
        )
        for artifact in artifacts
    }
    return SaveSnapshotWire(run_id=run_id, artifacts=named)


def project_save_report(
    report: SaveReport,
    artifacts: tuple[ArtifactSnapshot, ...],
) -> SaveSnapshotWire:
    """Encode the attempted Run identity and artifacts in one synchronous report.

    report comes directly from SaveControl and retains the acquisition's run_id
    even if every output fails. artifacts is the owner's committed read model
    immediately after that call and supplies aggregate output status. Unselected
    artifacts and previous outputs are not part of this response. This
    performs no RPC, path planning or I/O.
    """
    written = {item.artifact for item in report.outputs}
    return project_save_snapshot(
        tuple(item for item in artifacts if item.name in written),
        run_id=report.run_id,
    )
