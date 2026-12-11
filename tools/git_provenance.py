"""Read Git provenance for tool outputs."""

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SnapshotRevision:
    """The capture checkout's HEAD hash and whether it has uncommitted changes."""

    commit: str
    dirty: bool


def read_snapshot_revision(checkout: Path) -> SnapshotRevision:
    """Read HEAD and porcelain status in checkout, including untracked files.

    Propagate Git execution errors rather than supplying a fallback revision.
    """
    commit = _git(checkout, "rev-parse", "HEAD")
    dirty = bool(_git(checkout, "status", "--porcelain", "--untracked-files=normal"))
    return SnapshotRevision(commit=commit, dirty=dirty)


def _git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()
