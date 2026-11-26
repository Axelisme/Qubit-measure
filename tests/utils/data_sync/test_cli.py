import io
import os
import shutil
import sys
from pathlib import Path

import pytest

from tests._filesystem import symlink_or_skip

from ._support import invoke, write_file


def test_unconfigured_copy_instructs_unattended_user_to_run_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO())

    assert invoke(tmp_path / "checkout", "copy", "push") == 2
    assert "sync_data.py setup" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("direction", "prefix"), [("push", ()), ("pull", ("alpha/notes",))]
)
def test_native_copy_preview_then_transfer_without_deleting(
    direction: str, prefix: tuple[str, ...], local_pair: tuple[Path, Path, Path]
) -> None:
    checkout, local, cloud = local_pair
    source, target = (local, cloud) if direction == "push" else (cloud, local)
    selected_source, selected_target = (
        source.joinpath(*prefix),
        target.joinpath(*prefix),
    )
    write_file(selected_source, "payload.txt", b"from source")
    write_file(selected_source, "ordinary-backup/notes.txt", b"backup")
    keep = write_file(selected_target, "keep.txt", b"only on target")
    write_file(source, "elsewhere/sibling.txt", b"outside named prefix")
    received = selected_target / "payload.txt"

    assert invoke(checkout, "copy", direction, *prefix, "--dry-run") == 0
    assert not received.exists() and keep.read_bytes() == b"only on target"

    assert invoke(checkout, "copy", direction, *prefix) == 0
    assert received.read_bytes() == b"from source"
    assert (selected_target / "ordinary-backup/notes.txt").read_bytes() == b"backup"
    assert keep.read_bytes() == b"only on target"
    assert (target / "elsewhere/sibling.txt").exists() == (not prefix)


@pytest.mark.parametrize(("direction", "prefix"), [("push", ("alpha",)), ("pull", ())])
def test_native_sync_previews_then_mirrors_without_changing_excluded_paths(
    direction: str, prefix: tuple[str, ...], local_pair: tuple[Path, Path, Path]
) -> None:
    checkout, local, cloud = local_pair
    source, target = (local, cloud) if direction == "push" else (cloud, local)
    selected_source, selected_target = (
        source.joinpath(*prefix),
        target.joinpath(*prefix),
    )
    write_file(selected_source, "payload.txt", b"from source")
    write_file(selected_source, ".data-sync/state.json", b"private")
    write_file(selected_source, "nested/busy.lock/payload.txt", b"locked directory")
    write_file(selected_source, "nested/other.lock", b"lock")
    (selected_source / "empty").mkdir()
    destination_only = write_file(selected_target, "remove.txt", b"only on target")
    protected = write_file(selected_target, "nested/.data-sync/state.json", b"keep")
    outside = write_file(target, "elsewhere/keep.txt", b"outside named prefix")
    broken = checkout / "Database"
    symlink_or_skip(broken, checkout.parent / "absent", target_is_directory=True)

    received = selected_target / "payload.txt"
    assert invoke(checkout, "sync", direction, *prefix, "--dry-run") == 0
    assert destination_only.exists() and not received.exists()

    assert invoke(checkout, "sync", direction, *prefix) == 0
    assert received.read_bytes() == b"from source"
    assert not destination_only.exists()
    assert not (selected_target / ".data-sync/state.json").exists()
    assert not (selected_target / "nested/busy.lock/payload.txt").exists()
    assert not (selected_target / "nested/other.lock").exists()
    assert not (selected_target / "empty").exists()
    assert protected.read_bytes() == b"keep"
    assert outside.exists() == bool(prefix)


def test_sync_propagates_native_missing_source_exit_without_deleting(
    local_pair: tuple[Path, Path, Path],
) -> None:
    checkout, _, cloud = local_pair
    keep = write_file(cloud, "absent/keep.txt", b"only in cloud")

    # rclone exit 3 means directory not found; the configured root still exists.
    assert invoke(checkout, "sync", "push", "absent") == 3
    assert keep.read_bytes() == b"only in cloud"


@pytest.mark.parametrize(
    ("prefix", "initialize", "winner"),
    [
        ((), ("--resync",), b"local wins"),
        (("alpha",), ("--resync-mode", "path2"), b"cloud wins by explicit mode"),
    ],
)
def test_bisync_initializes_then_tracks_changes_in_both_directions(
    prefix: tuple[str, ...],
    initialize: tuple[str, ...],
    winner: bytes,
    local_pair: tuple[Path, Path, Path],
) -> None:
    checkout, local, cloud = local_pair
    left, right = local.joinpath(*prefix), cloud.joinpath(*prefix)
    local_initial, remote_initial = b"local wins", b"cloud wins by explicit mode"
    left_same = write_file(left, "same-name.txt", local_initial)
    right_same = write_file(right, "same-name.txt", remote_initial)
    # Give the different versions well-separated mtimes, with Path1 older.
    os.utime(left_same, (1_700_000_000, 1_700_000_000))
    os.utime(right_same, (1_700_001_000, 1_700_001_000))
    write_file(left, "local.txt", b"local only")
    remove_left = write_file(left, "remove.txt", b"will be deleted")
    write_file(right, "cloud.txt", b"cloud only")
    write_file(right, "nested/.data-sync/state.json", b"do not download")
    write_file(left, "nested/item.lock", b"do not upload")
    write_file(local, "sibling.txt", b"outside named scope")
    if not prefix:
        write_file(local, "alpha/item.txt", b"also visible in the nested scope")

    assert invoke(checkout, "bisync", *prefix, *initialize, "--dry-run") == 0
    assert left_same.read_bytes() == local_initial
    assert right_same.read_bytes() == remote_initial
    assert not (left / "cloud.txt").exists() and not (right / "local.txt").exists()
    assert invoke(checkout, "bisync", *prefix) == 7

    assert invoke(checkout, "bisync", *prefix, *initialize) == 0
    assert left_same.read_bytes() == right_same.read_bytes() == winner
    assert (left / "cloud.txt").read_bytes() == b"cloud only"
    assert (right / "local.txt").read_bytes() == b"local only"
    assert (right / "remove.txt").read_bytes() == b"will be deleted"
    assert (cloud / "sibling.txt").exists() == (not prefix)
    assert not (left / "nested/.data-sync/state.json").exists()
    assert not (right / "nested/item.lock").exists()

    # No initialization flag on later runs: the same path pair uses its native history.
    remove_left.unlink()
    write_file(left, "new-local.txt", b"new local")
    write_file(right, "new-cloud.txt", b"new cloud")
    assert invoke(checkout, "bisync", *prefix) == 0
    assert (left / "new-cloud.txt").read_bytes() == b"new cloud"
    assert (right / "new-local.txt").read_bytes() == b"new local"
    assert not (right / "remove.txt").exists()
    # Neither the root history nor the prefixed history initializes the other scope.
    other_scope = () if prefix else ("alpha",)
    assert invoke(checkout, "bisync", *other_scope) == 7


@pytest.mark.skipif(os.name == "nt", reason="Inject answers into native POSIX stdin")
@pytest.mark.parametrize(("reply", "removed"), [(b"n\n", False), (b"y\n", True)])
def test_interactive_sync_respects_native_confirmation(
    local_pair: tuple[Path, Path, Path],
    reply: bytes,
    removed: bool,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    same = write_file(local, "shared.txt", b"both sides")
    shutil.copy2(same, cloud / same.name)
    target = write_file(cloud, "delete-me.txt", b"candidate for deletion")
    answers = write_file(checkout.parent, "answers.txt", reply * 16)

    with answers.open("rb") as stdin:
        original = os.dup(0)
        try:
            os.dup2(stdin.fileno(), 0)
            assert invoke(checkout, "sync", "push", "--interactive") == 0
        finally:
            os.dup2(original, 0)
            os.close(original)
    assert "delete-me.txt" in capfd.readouterr().out
    assert target.exists() is not removed


def test_copy_omits_links_and_rejects_a_prefix_through_one(
    local_pair: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    checkout, local, cloud = local_pair
    outside = checkout.parent / "outside"
    keep = write_file(outside, "child/keep.txt", b"outside scope")
    symlink_or_skip(local / "alias", outside, target_is_directory=True)
    write_file(local, "payload.txt", b"in scope")

    assert invoke(checkout, "copy", "push") == 0
    assert not (cloud / "alias").exists(follow_symlinks=False)
    assert (cloud / "payload.txt").read_bytes() == b"in scope"
    assert invoke(checkout, "copy", "push", "alias/child") == 1
    assert str(local / "alias") in capsys.readouterr().err
    assert not (cloud / "alias").exists(follow_symlinks=False)
    assert keep.read_bytes() == b"outside scope"


@pytest.mark.parametrize(
    "prefix", ["../outside", "nested/.DATA-SYNC", "work.lock/child"]
)
def test_copy_rejects_prefixes_that_could_bypass_scope_or_filters(
    local_pair: tuple[Path, Path, Path], prefix: str, capsys: pytest.CaptureFixture[str]
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, f"{prefix}/keep.txt", b"must not send")

    assert invoke(checkout, "copy", "push", prefix) == 1
    assert "Invalid prefix" in capsys.readouterr().err
    assert not any(cloud.iterdir())


def test_copy_rejects_a_local_file_as_prefix(
    local_pair: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "not-a-directory", b"keep local")

    assert invoke(checkout, "copy", "push", "not-a-directory") == 1
    assert "prefix is not a directory" in capsys.readouterr().err
    assert not any(cloud.iterdir())


def test_sync_does_not_treat_a_missing_configured_local_root_as_empty(
    local_pair: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    checkout, local, cloud = local_pair
    keep = write_file(cloud, "keep.txt", b"do not delete")
    local.rmdir()

    assert invoke(checkout, "sync", "push") == 1
    assert "existing directory" in capsys.readouterr().err
    assert keep.read_bytes() == b"do not delete"


def test_sources_lists_gui_projects_without_needing_a_local_root(
    local_pair: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    checkout, local, cloud = local_pair
    write_file(cloud, "alpha/result/notes.txt", b"a project")
    write_file(cloud, "beta/Database/notes.txt", b"another project")
    write_file(cloud, "notes/items.txt", b"not a GUI project")
    local.rmdir()
    capsys.readouterr()

    assert invoke(checkout, "sources") == 0
    assert capsys.readouterr().out.splitlines() == ["alpha", "beta"]
