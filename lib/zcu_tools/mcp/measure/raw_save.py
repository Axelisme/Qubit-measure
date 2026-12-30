"""Typed captures of synchronous native Save reports for MCP callers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SaveOutput:
    """One destination from the native owner's latest attempt.

    path is an absolute local path.
    status is reserved, saved or failed; reserved does not confirm a write.
    error is the owner's failure diagnostic, or None for other outputs.
    """

    path: str
    status: Literal["reserved", "saved", "failed"]
    error: str | None = None


@dataclass(frozen=True)
class SaveArtifact:
    """One whole native artifact, without a second persistence policy.

    status is the owner's aggregate: Not saved, Saved, Partially saved or
    Unsaved changes. files keeps the artifact's order.
    """

    status: Literal["Not saved", "Saved", "Partially saved", "Unsaved changes"]
    files: list[SaveOutput]


@dataclass(frozen=True)
class SaveReport:
    """The complete synchronous tab.save_artifacts wire reply.

    run_id is the immutable acquisition identity generated during Run and
    retained by every Save attempt, including when all outputs fail. It does
    not indicate persistence success; each output's status/error does.
    artifacts maps artifact names to all their files from this attempt; an empty map
    means no attempted capture.
    Reports do not accumulate successful prefixes from earlier saves.
    Paths describe local outputs, not a guarantee that the files still exist.
    """

    run_id: str
    artifacts: dict[str, SaveArtifact]


@dataclass(frozen=True)
class RawDataState:
    """Owner-observed raw persistence for one fixed Run/Load.

    run_id is native acquisition identity even before saving, or None without
    metadata. saved is the owner's fully saved data flag. Neither
    analysis artifacts nor a non-null run_id imply that raw was saved.
    """

    run_id: str | None
    saved: bool
