"""What a Save writes: named artifacts made of files, whatever those files hold."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from zcu_tools.utils import atomic_replace

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArtifactFile:
    """One file: where it goes and how to write it.

    path is absolute and contains no symlink. write creates the file at the path it
    is given, which keeps path's file name, and raises on failure; its return value
    is ignored. Every Save calls it, on the saving thread.
    """

    path: Path
    write: Callable[[Path], object]


@dataclass(frozen=True)
class Artifact:
    """One storage unit: files saved together under one name."""

    name: str
    files: tuple[ArtifactFile, ...]


@dataclass(frozen=True)
class OutputResult:
    """How the latest write of one artifact's file went.

    error is the reason for a failed file and None for a saved one.
    """

    artifact: str
    path: Path
    status: Literal["saved", "failed"]
    error: str | None = None


def save_artifacts(artifacts: Iterable[Artifact]) -> tuple[OutputResult, ...]:
    """Rewrite every file in order and report each one.

    A file replaces its previous version only once complete. A failure keeps the
    previous version, is reported, and does not stop the other files.
    """
    return tuple(
        _save_file(artifact.name, file)
        for artifact in artifacts
        for file in artifact.files
    )


def _save_file(artifact: str, file: ArtifactFile) -> OutputResult:
    try:
        if file.path.resolve() != file.path:
            raise ValueError(f"{file.path}: a symlink leads to another place")
        file.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=file.path.parent, prefix=".saving-") as folder:
            # Labber logs are labelled from the file name, so stage under the same one.
            staged = Path(folder) / file.path.name
            file.write(staged)
            atomic_replace(staged, file.path)
    except Exception as error:
        # Isolate this file; the others are still written.
        logger.exception("Failed saving %s", file.path)
        reason = f"{type(error).__name__}: {error}"
        return OutputResult(artifact, file.path, "failed", reason)
    return OutputResult(artifact, file.path, "saved")
