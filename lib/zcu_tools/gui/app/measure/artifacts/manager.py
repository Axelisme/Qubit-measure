"""The list of artifacts Save All writes, and how each latest Save went."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

from zcu_tools.experiment.artifacts import Artifact, OutputResult, save_artifacts
from zcu_tools.gui.expected_error import FailedPreconditionError


class SaveStatus(str, Enum):
    """Current artifact state, derived from its latest outputs and later changes."""

    NOT_SAVED = "not_saved"
    SAVED = "saved"
    PARTIALLY_SAVED = "partially_saved"
    UNSAVED_CHANGES = "unsaved_changes"


@dataclass(frozen=True)
class OutputSnapshot:
    """One file: reserved before its first Save, then its latest outcome.

    error is the reason for a failed file and None otherwise.
    """

    path: Path
    status: Literal["reserved", "saved", "failed"]
    error: str | None


@dataclass(frozen=True)
class ArtifactSnapshot:
    """One artifact's name, ordered files, and aggregate SaveStatus."""

    name: str
    files: tuple[OutputSnapshot, ...]
    status: SaveStatus


def has_unsaved_data(artifacts: Iterable[ArtifactSnapshot]) -> bool:
    """Return whether closing the tab would lose measured data."""
    return any(
        item.name == "data" and item.status is not SaveStatus.SAVED
        for item in artifacts
    )


class SaveManager:
    """The list of artifacts one Run or opened file can save.

    It knows artifacts only, not what they hold or who made them: whoever produces
    an artifact puts it here and takes it out. Use on State's owner thread.
    """

    def __init__(self) -> None:
        self._artifacts: dict[str, Artifact] = {}
        self._written: dict[str, dict[Path, OutputResult]] = {}
        self._changed: set[str] = set()

    def replace(self, old: Collection[str], new: Sequence[Artifact]) -> None:
        """Take out the artifacts named old, then append new as not saved.

        Names not in the list are ignored, and no file is deleted. A name or path
        already used raises ValueError and changes nothing.
        """
        artifacts = {
            name: artifact
            for name, artifact in self._artifacts.items()
            if name not in old
        }
        paths = {file.path for item in artifacts.values() for file in item.files}
        for artifact in new:
            if artifact.name in artifacts:
                raise ValueError(f"Artifact name {artifact.name!r} is already used")
            artifacts[artifact.name] = artifact
            for file in artifact.files:
                if file.path in paths:
                    raise ValueError(f"Two artifact files would write {file.path}")
                paths.add(file.path)
        self._artifacts = artifacts
        for name in (*old, *(artifact.name for artifact in new)):
            self._written.pop(name, None)
            self._changed.discard(name)

    def mark_changed(self, name: str) -> None:
        """Report name as changed until its next Save."""
        self._changed.add(name)

    def select(self, names: Sequence[str] | None) -> tuple[str, ...]:
        """Return names once each, or the whole list for None, without saving.

        An unknown name or an empty selection raises FailedPreconditionError.
        """
        names = tuple(dict.fromkeys(self._artifacts if names is None else names))
        unknown = [name for name in names if name not in self._artifacts]
        if unknown:
            raise FailedPreconditionError(
                f"No artifact named {', '.join(map(repr, unknown))}; "
                f"available: {', '.join(self._artifacts) or 'none'}"
            )
        if not names:
            raise FailedPreconditionError("There is nothing to save")
        return names

    def save(self, names: Sequence[str] | None = None) -> tuple[OutputResult, ...]:
        """Rewrite the artifacts select returns; its errors precede any write.

        Failed files are reported and do not stop the others.
        """
        names = self.select(names)
        results = save_artifacts(self._artifacts[name] for name in names)
        for name in names:
            self._written[name] = {
                item.path: item for item in results if item.artifact == name
            }
            self._changed.discard(name)
        return results

    def snapshots(self) -> tuple[ArtifactSnapshot, ...]:
        """Show each artifact's latest outputs, or its planned paths, without I/O."""
        return tuple(self._snapshot(artifact) for artifact in self._artifacts.values())

    def _snapshot(self, artifact: Artifact) -> ArtifactSnapshot:
        written = self._written.get(artifact.name, {})
        files = tuple(
            OutputSnapshot(file.path, "reserved", None)
            if (item := written.get(file.path)) is None
            else OutputSnapshot(file.path, item.status, item.error)
            for file in artifact.files
        )
        outcomes = {file.status for file in files}
        if "saved" not in outcomes:
            status = SaveStatus.NOT_SAVED
        elif artifact.name in self._changed:
            status = SaveStatus.UNSAVED_CHANGES
        elif outcomes == {"saved"}:
            status = SaveStatus.SAVED
        else:
            status = SaveStatus.PARTIALLY_SAVED
        return ArtifactSnapshot(artifact.name, files, status)
