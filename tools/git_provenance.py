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


@dataclass(frozen=True)
class TestedState:
    """Git facts for one measurement attempt or reference check.

    head is the HEAD commit hash; tree is that commit's tree hash.
    dirty means normal porcelain status returned at least one entry.
    cwd is the actual directory used to run Git, not necessarily the checkout root.
    """

    head: str
    tree: str
    dirty: bool
    cwd: str


def read_tested_state(checkout: Path) -> TestedState:
    """Read measurement provenance from checkout, honoring normal Git status.

    Git errors propagate. Unlike snapshot capture, untracked file reporting
    follows the checkout's Git configuration.
    """
    checkout = checkout.resolve()
    return TestedState(
        head=_git(checkout, "rev-parse", "HEAD"),
        tree=_git(checkout, "rev-parse", "HEAD^{tree}"),
        dirty=bool(_git(checkout, "status", "--porcelain")),
        cwd=str(checkout),
    )


def _git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()
