"""The Git adapter reads revision facts from the caller's checkout."""

import subprocess
from pathlib import Path

import pytest

from tools import git_provenance
from tools.git_provenance import SnapshotRevision, read_snapshot_revision

pytestmark = pytest.mark.requires_subprocess


def test_snapshot_revision_reports_clean_tracked_and_untracked_states(
    snapshot_checkout: tuple[Path, str],
) -> None:
    checkout, commit = snapshot_checkout
    # Capture reports untracked files even if normal Git status hides them.
    subprocess.run(
        ["git", "config", "status.showUntrackedFiles", "no"], cwd=checkout, check=True
    )
    assert read_snapshot_revision(checkout) == SnapshotRevision(
        commit=commit, dirty=False
    )

    untracked = checkout / "untracked"
    untracked.touch()
    assert read_snapshot_revision(checkout) == SnapshotRevision(
        commit=commit, dirty=True
    )

    untracked.unlink()
    (checkout / "tracked").write_text("modified\n", encoding="utf-8")
    assert read_snapshot_revision(checkout) == SnapshotRevision(
        commit=commit, dirty=True
    )


def test_tested_state_reports_head_tree_status_and_query_directory(
    snapshot_checkout: tuple[Path, str],
) -> None:
    checkout, commit = snapshot_checkout
    tree = subprocess.check_output(
        ["git", "log", "-1", "--format=%T"], cwd=checkout, text=True
    ).strip()
    subdir = checkout / "subdir"
    subdir.mkdir()
    clean = git_provenance.read_tested_state(subdir)
    assert clean == git_provenance.TestedState(commit, tree, False, str(subdir))

    (subdir / "untracked").touch()
    assert git_provenance.read_tested_state(subdir).dirty
    subprocess.run(
        ["git", "config", "status.showUntrackedFiles", "no"], cwd=checkout, check=True
    )
    assert git_provenance.read_tested_state(subdir) == clean

    (checkout / "tracked").write_text("modified\n", encoding="utf-8")
    assert git_provenance.read_tested_state(subdir) == git_provenance.TestedState(
        commit, tree, True, str(subdir)
    )


def test_snapshot_revision_propagates_git_failure(
    snapshot_checkout: tuple[Path, str],
) -> None:
    checkout, _ = snapshot_checkout
    subprocess.run(
        ["git", "symbolic-ref", "HEAD", "refs/heads/unborn"], cwd=checkout, check=True
    )
    with pytest.raises(subprocess.CalledProcessError):
        read_snapshot_revision(checkout)
