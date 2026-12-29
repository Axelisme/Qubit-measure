"""Typed captures of synchronous native Save reports for MCP callers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SaveOutput:
    """One destination from the native owner's latest attempt.

    format is data_h5, labber, png or json. path is an absolute local path.
    status is reserved, saved or failed; reserved does not confirm a write.
    error is the owner's failure diagnostic, or None for other outputs.
    """

    format: Literal["data_h5", "labber", "png", "json"]
    path: str
    status: Literal["reserved", "saved", "failed"]
    error: str | None = None


@dataclass(frozen=True)
class SaveArtifact:
    """One whole native artifact, without a second persistence policy.

    status is the owner's aggregate: Not saved, Saved, Partially saved or
    Unsaved changes. members maps data, figure:<name> or analysis:<pane> to
    ordered outputs. Member kinds remain distinct even when names coincide.
    """

    status: Literal["Not saved", "Saved", "Partially saved", "Unsaved changes"]
    members: dict[str, list[SaveOutput]]


@dataclass(frozen=True)
class SaveReport:
    """The complete synchronous tab.save_data/tab.save_artifacts wire reply.

    run_id is the immutable acquisition identity generated during Run and
    retained by every Save attempt, including when all outputs fail. It does
    not indicate persistence success; each output's status/error does.
    artifacts maps opaque sections to opaque artifact names and all their
    members/outputs from this attempt; an empty map means no attempted capture.
    Reports do not accumulate successful prefixes from earlier saves.
    Paths describe local outputs, not a guarantee that the files still exist.
    """

    run_id: str
    artifacts: dict[str, dict[str, SaveArtifact]]


@dataclass(frozen=True)
class RawDataState:
    """Owner-observed raw persistence for one fixed Run/Load.

    run_id is native acquisition identity even before saving, or None without
    metadata. saved is the owner's fully Saved measurement_data flag. Neither
    analysis artifacts nor a non-null run_id imply that raw was saved.
    """

    run_id: str | None
    saved: bool
