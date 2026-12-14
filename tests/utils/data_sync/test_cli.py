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
    ("scope", "expected"),
    [
        ((), {"preferred"}),
        (("elsewhere",), {"elsewhere"}),
        (("--all",), {"preferred", "elsewhere"}),
    ],
)
def test_copy_uses_saved_prefix_unless_scope_is_explicit(
    scope: tuple[str, ...],
    expected: set[str],
    local_pair: tuple[Path, Path, Path],
) -> None:
    checkout, local, cloud = local_pair
    assert invoke(checkout, "link", "preferred") == 0
    for prefix in ("preferred", "elsewhere"):
        write_file(local, f"{prefix}/payload.txt", prefix.encode())

    assert invoke(checkout, "copy", "push", *scope) == 0
    assert {path.parent.name for path in cloud.glob("*/payload.txt")} == expected


@pytest.mark.parametrize(
    ("direction", "prefix"), [("push", ()), ("pull", ("alpha/notes",))]
)
def test_native_copy_preview_then_transfer_without_deleting(
    direction: str,
    prefix: tuple[str, ...],
    local_pair: tuple[Path, Path, Path],
    capfd: pytest.CaptureFixture[str],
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
    scope = prefix or ("--all",)

    assert invoke(checkout, "copy", direction, *scope, "--dry-run") == 0
    assert "Transferred:" in capfd.readouterr().out
    assert not received.exists() and keep.read_bytes() == b"only on target"

    assert invoke(checkout, "copy", direction, *scope) == 0
    assert "Transferred:" in capfd.readouterr().out
    assert received.read_bytes() == b"from source"
    assert (selected_target / "ordinary-backup/notes.txt").read_bytes() == b"backup"
    assert keep.read_bytes() == b"only on target"
    assert (target / "elsewhere/sibling.txt").exists() == (not prefix)


@pytest.mark.parametrize(("direction", "prefix"), [("push", ("alpha",)), ("pull", ())])
def test_native_sync_previews_then_mirrors_without_changing_excluded_paths(
    direction: str,
    prefix: tuple[str, ...],
    local_pair: tuple[Path, Path, Path],
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    source, target = (local, cloud) if direction == "push" else (cloud, local)
    selected_source, selected_target = (
        source.joinpath(*prefix),
        target.joinpath(*prefix),
    )
    write_file(selected_source, "payload.txt", b"from source")
    write_file(selected_source, ".DATA-Sync/state.json", b"private")
    write_file(selected_source, "nested/busy.LoCK/payload.txt", b"locked directory")
    write_file(selected_source, "nested/other.LOCK", b"lock")
    (selected_source / "empty").mkdir()
    destination_only = write_file(selected_target, "remove.txt", b"only on target")
    protected = write_file(selected_target, "nested/.DATA-SYNC/state.json", b"keep")
    outside = write_file(target, "elsewhere/keep.txt", b"outside named prefix")
    if prefix:
        assert invoke(checkout, "setup", "--prefix", prefix[0]) == 0
        (checkout / "Database").resolve(strict=True).rmdir()
        scope = ()
    else:
        symlink_or_skip(
            checkout / "Database", checkout.parent / "absent", target_is_directory=True
        )
        scope = ("--all",)
    received = selected_target / "payload.txt"
    assert invoke(checkout, "sync", direction, *scope, "--dry-run") == 0
    assert "Transferred:" in capfd.readouterr().out
    assert destination_only.exists() and not received.exists()

    assert invoke(checkout, "sync", direction, *scope) == 0
    assert "Transferred:" in capfd.readouterr().out
    assert received.read_bytes() == b"from source"
    assert not destination_only.exists()
    assert not (selected_target / ".DATA-Sync/state.json").exists()
    assert not (selected_target / "nested/busy.LoCK/payload.txt").exists()
    assert not (selected_target / "nested/other.LOCK").exists()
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
    capfd: pytest.CaptureFixture[str],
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
    write_file(right, "nested/.DATA-sync/state.json", b"do not download")
    write_file(left, "nested/item.LOCK", b"do not upload")
    write_file(local, "sibling.txt", b"outside named scope")
    if prefix:
        assert invoke(checkout, "setup", "--prefix", prefix[0]) == 0
        scope = ()
    else:
        write_file(local, "alpha/item.txt", b"also visible in the nested scope")
        scope = ("--all",)

    assert invoke(checkout, "bisync", *scope, *initialize, "--dry-run") == 0
    assert "Transferred:" in capfd.readouterr().out
    assert left_same.read_bytes() == local_initial
    assert right_same.read_bytes() == remote_initial
    assert not (left / "cloud.txt").exists() and not (right / "local.txt").exists()
    assert invoke(checkout, "bisync", *scope) == 7
    capfd.readouterr()

    assert invoke(checkout, "bisync", *scope, *initialize) == 0
    assert "Transferred:" in capfd.readouterr().out
    assert left_same.read_bytes() == right_same.read_bytes() == winner
    assert (left / "cloud.txt").read_bytes() == b"cloud only"
    assert (right / "local.txt").read_bytes() == b"local only"
    assert (right / "remove.txt").read_bytes() == b"will be deleted"
    assert (cloud / "sibling.txt").exists() == (not prefix)
    assert not (left / "nested/.DATA-sync/state.json").exists()
    assert not (right / "nested/item.LOCK").exists()

    # No initialization flag on later runs: the same path pair uses its native history.
    remove_left.unlink()
    write_file(left, "new-local.txt", b"new local")
    write_file(right, "new-cloud.txt", b"new cloud")
    assert invoke(checkout, "bisync", *scope) == 0
    assert "Transferred:" in capfd.readouterr().out
    assert (left / "new-cloud.txt").read_bytes() == b"new cloud"
    assert (right / "new-local.txt").read_bytes() == b"new local"
    assert not (right / "remove.txt").exists()
    # Neither the root history nor the prefixed history initializes the other scope.
    other_scope = ("--all",) if prefix else ("alpha",)
    assert invoke(checkout, "bisync", *other_scope) == 7


def test_bisync_moves_renamed_run_on_path2_without_retransferring(
    local_pair: tuple[Path, Path, Path],
) -> None:
    checkout, local, cloud = local_pair
    old = "runs/20261019T100121Z-9ab245"
    new = "runs/twotone.flux_dep.freq_20261019T100121Z-9ab245"
    write_file(local, f"{old}/data.h5", b"run data")
    # Keep one rename below bisync's default deletion limit.
    write_file(local, "keep-a.txt", b"first unchanged file")
    write_file(local, "keep-b.txt", b"second unchanged file")
    assert invoke(checkout, "bisync", "--all", "--resync") == 0
    previous = (cloud / old / "data.h5").stat()

    (local / old).rename(local / new)
    assert invoke(checkout, "bisync", "--all") == 0

    renamed = cloud / new / "data.h5"
    assert renamed.read_bytes() == b"run data"
    assert os.path.samestat(previous, renamed.stat())
    assert not (cloud / old).exists()


@pytest.mark.parametrize(
    ("command", "tracks_renames"),
    [
        pytest.param(("bisync", "--resync"), False, id="resync"),
        pytest.param(("bisync", "--resync-mode", "newer"), False, id="resync-mode"),
        pytest.param(("bisync",), True, id="bisync"),
        pytest.param(("copy", "push"), False, id="copy"),
        pytest.param(("sync", "push"), True, id="sync"),
    ],
)
@pytest.mark.parametrize(
    "disabled_flag",
    [
        pytest.param(None, id="defaults"),
        pytest.param("RCLONE_FAST_LIST", id="fast-list-opt-out"),
        pytest.param("RCLONE_TRACK_RENAMES", id="track-renames-opt-out"),
    ],
)
def test_transfers_pass_applicable_rclone_defaults_unless_overridden(
    command: tuple[str, ...],
    tracks_renames: bool,
    disabled_flag: str | None,
    local_pair: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    payload = write_file(local, "shared.txt", b"both sides")
    shutil.copy2(payload, cloud / payload.name)
    if command == ("bisync",):
        assert invoke(checkout, "bisync", "--all", "--resync") == 0

    monkeypatch.setenv("RCLONE_LOG_LEVEL", "DEBUG")
    if disabled_flag is not None:
        monkeypatch.setenv(disabled_flag, "false")

    assert invoke(checkout, *command, "--all", "--dry-run") == 0
    # The local alias cannot show Drive's batching, and rclone can exit 0 even
    # when a flag has no effect. Inspect the actual child argv.
    (native_start,) = (
        line
        for line in capfd.readouterr().err.splitlines()
        if "starting with parameters" in line
    )
    assert ('"--fast-list"' in native_start) == (disabled_flag != "RCLONE_FAST_LIST")
    assert ('"--track-renames"' in native_start) == (
        tracks_renames and disabled_flag != "RCLONE_TRACK_RENAMES"
    )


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
            assert invoke(checkout, "sync", "push", "--all", "--interactive") == 0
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

    assert invoke(checkout, "copy", "push", "--all") == 0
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


def test_copy_rejects_an_alias_for_a_protected_prefix_component(
    local_pair: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, local, cloud = local_pair
    alias = local.resolve() / "BUSYAP~1"
    write_file(alias, "child/keep.txt", b"must not send")
    real_resolve = Path.resolve

    def resolve_alias(path: Path, strict: bool = False) -> Path:
        if path == alias:
            return alias.with_name("Busy apparatus.LOCK")
        return real_resolve(path, strict=strict)

    # Model a filesystem returning an NTFS long name without requiring 8.3
    # aliases to be enabled on the test volume. Keep the CLI and rclone real.
    monkeypatch.setattr(Path, "resolve", resolve_alias)
    assert invoke(checkout, "copy", "push", "BUSYAP~1/child") == 1
    assert "Busy apparatus.LOCK" in capsys.readouterr().err
    assert not any(cloud.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX directory mode bits")
def test_sync_defers_inaccessible_prefix_to_rclone_without_deleting(
    local_pair: tuple[Path, Path, Path], capfd: pytest.CaptureFixture[str]
) -> None:
    checkout, local, cloud = local_pair
    source = write_file(local, "restricted/run/measurement.txt", b"inaccessible data")
    keep = write_file(cloud, "restricted/run/keep.txt", b"stay on cloud")
    restricted = local / "restricted"
    restricted.chmod(0o000)
    try:
        if os.access(source, os.F_OK):
            pytest.skip("Process can traverse directories without mode permissions")
        # The pinned local backend reports an unsearchable path as not found.
        assert invoke(checkout, "sync", "push", "restricted/run") == 3
    finally:
        restricted.chmod(0o700)
    assert "Failed to sync" in capfd.readouterr().err
    assert keep.read_bytes() == b"stay on cloud"


def test_copy_rejects_a_local_file_as_prefix(
    local_pair: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "not-a-directory", b"keep local")

    assert invoke(checkout, "copy", "push", "not-a-directory") == 1
    assert "prefix is not a directory" in capsys.readouterr().err
    assert not any(cloud.iterdir())


def test_copy_ignores_a_checkout_link_misdirected_to_the_saved_root(
    local_pair: tuple[Path, Path, Path],
) -> None:
    checkout, local, cloud = local_pair
    symlink_or_skip(checkout / "result", local, target_is_directory=True)
    write_file(local, "sample/keep.txt", b"from LabData")

    assert invoke(checkout, "copy", "push", "sample") == 0
    assert (cloud / "sample/keep.txt").read_bytes() == b"from LabData"


def test_sync_does_not_treat_a_missing_configured_local_root_as_empty(
    local_pair: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    checkout, local, cloud = local_pair
    keep = write_file(cloud, "keep.txt", b"do not delete")
    local.rmdir()

    assert invoke(checkout, "sync", "push", "--all") == 1
    assert "existing directory" in capsys.readouterr().err
    assert keep.read_bytes() == b"do not delete"


def test_sources_lists_gui_projects_without_needing_a_local_root(
    local_pair: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    checkout, local, cloud = local_pair
    write_file(cloud, "alpha/result/notes.txt", b"a project")
    write_file(cloud, "beta/Database/notes.txt", b"another project")
    write_file(cloud, ".data-sync/result/notes.txt", b"a GUI-only source")
    write_file(
        cloud, "session.LOCK/run/Database/notes.txt", b"a GUI-only nested source"
    )
    write_file(cloud, "notes/items.txt", b"not a GUI project")
    local.rmdir()
    capsys.readouterr()

    assert invoke(checkout, "sources") == 0
    output = capsys.readouterr()
    assert output.out.splitlines() == [
        ".data-sync",
        "alpha",
        "beta",
        "session.LOCK/run",
    ]
    assert "Invalid prefix" not in output.err
