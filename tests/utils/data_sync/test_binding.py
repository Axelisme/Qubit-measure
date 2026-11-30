import io
import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from zcu_tools.utils.data_sync import rclone, setup

from tests._filesystem import symlink_or_skip

from ._support import invoke as _run


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "checkout & 100%! 測試"
    path.mkdir()
    monkeypatch.chdir(path)
    (tmp_path / "account").mkdir()
    (tmp_path / "account" / "rclone.conf").touch()
    # Replace only the external download and browser selection.
    monkeypatch.setattr(rclone, "prepare_rclone", lambda cache: cache / "rclone")
    monkeypatch.setattr(setup, "select_remote_root", lambda *args, **kwargs: "lab:Data")
    return path


def _configure(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (checkout.parent / "Labdata").mkdir(exist_ok=True)
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n\n"))
    assert _run(checkout, "setup", "--labdata", "../Labdata") == 0


def _remove_data_link(link: Path) -> None:
    if link.is_junction():
        link.rmdir()
    else:
        link.unlink()


@pytest.mark.parametrize(
    ("labdata", "use_flag"), [("../Labdata & 100%! 資料", True), ("Labdata", False)]
)
def test_setup_saves_roots_and_link_keeps_existing_data(
    labdata: str,
    use_flag: bool,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = (checkout / labdata / "alice/pc1").resolve()
    (root / "Database").mkdir(parents=True)
    (root / "Database" / "existing").write_text("keep", encoding="utf-8")
    args = ["setup"]
    if use_flag:
        args += ["--labdata", labdata]
    setup_input = "\npreferred/run\n" if use_flag else f"{labdata}\n\npreferred/run\n"

    monkeypatch.setattr(sys, "stdin", io.StringIO(setup_input))
    assert _run(checkout, *args) == 0
    links = [checkout / "result", checkout / "Database"]
    assert not any(link.exists(follow_symlinks=False) for link in links)
    capsys.readouterr()
    assert _run(checkout, "status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["configured"] and not status["bound"]
    assert status["default_prefix"] == "preferred/run"

    settings = checkout / ".data-sync" / "sync.json"
    saved = settings.read_bytes()
    account = checkout.parent / "account" / "rclone.conf"
    account.unlink()
    assert _run(checkout, "link", "alice/pc1") == 0
    assert settings.read_bytes() == saved
    account.touch()
    assert (checkout / "Database" / "existing").read_text(encoding="utf-8") == "keep"
    (checkout / "result" / "measurement").write_text("data", encoding="utf-8")
    assert (root / "result" / "measurement").read_text(encoding="utf-8") == "data"

    for link in links:
        assert link.resolve(strict=True) == root / link.name
        if sys.platform == "win32":
            assert link.is_junction()
        else:
            assert link.is_symlink()
    link_ids = [link.lstat().st_ino for link in links]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n\n"))
    assert _run(checkout, *args) == 0
    assert [link.lstat().st_ino for link in links] == link_ids
    capsys.readouterr()

    assert _run(checkout, "status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["configured"] and status["bound"]
    assert status["prefix"] == "alice/pc1"
    assert status["default_prefix"] == "preferred/run"
    assert status["labdata"] == str(root.parent.parent)
    assert status["remote_root"] == "lab:Data"


def test_setup_retries_undecodable_terminal_path_without_reopening_picker(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = checkout.parent / "量測資料"
    root.mkdir()
    select_remote = Mock(return_value="lab:Data")
    monkeypatch.setattr(setup, "select_remote_root", select_remote)
    # Model the terminal delivering a malformed line and then a fresh line.
    stdin = io.StringIO()
    monkeypatch.setattr(stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(
        stdin,
        "readline",
        Mock(
            side_effect=[
                UnicodeDecodeError(
                    "utf-8", b"\xe3../LabData\n", 0, 1, "invalid continuation byte"
                ),
                "../量測資料\n",
                "\n",
                "\n",
            ]
        ),
    )
    monkeypatch.setattr(sys, "stdin", stdin)

    assert _run(checkout, "setup") == 0
    select_remote.assert_called_once()
    error = capsys.readouterr().err
    assert "Local LabData path" in error and "Retype" in error
    assert _run(checkout, "status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["remote_root"] == "lab:Data"
    assert status["labdata"] == str(root.resolve())


def test_setup_rejects_undecodable_redirected_path_input(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with io.TextIOWrapper(io.BytesIO(b"\xe3../LabData\n\n"), encoding="utf-8") as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        assert _run(checkout, "setup") == 1

    output = capsys.readouterr()
    assert "Local LabData path" in output.err and "utf-8" in output.err
    assert output.out.count("Existing local LabData root") == 1
    assert not (checkout / ".data-sync" / "sync.json").exists()


def test_setup_enter_keeps_saved_roots_without_starting_rclone(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure(checkout, monkeypatch)
    settings = checkout / ".data-sync" / "sync.json"
    os.utime(settings, (1_000_000_000, 1_000_000_000))
    mtime = settings.stat().st_mtime_ns
    capsys.readouterr()

    def unexpected_rclone(cache: Path) -> Path:
        pytest.fail(f"started rclone using {cache} to keep saved roots")

    monkeypatch.setattr(rclone, "prepare_rclone", unexpected_rclone)
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n\n"))

    assert _run(checkout, "setup") == 0
    output = capsys.readouterr().out
    assert "lab:Data" in output
    assert str(checkout.parent / "Labdata") in output
    assert settings.stat().st_mtime_ns == mtime


def test_setup_changes_only_the_default_prefix_without_starting_rclone(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure(checkout, monkeypatch)
    assert _run(checkout, "link", "linked") == 0
    settings = checkout / ".data-sync" / "sync.json"
    saved_roots = settings.read_bytes()

    def unexpected_rclone(cache: Path) -> Path:
        pytest.fail(f"started rclone at {cache} to change the default prefix")

    monkeypatch.setattr(rclone, "prepare_rclone", unexpected_rclone)
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    assert _run(checkout, "setup", "--prefix", "preferred/run") == 0
    assert settings.read_bytes() == saved_roots
    capsys.readouterr()

    assert _run(checkout, "status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["default_prefix"] == "preferred/run"
    assert status["prefix"] == "linked"
    assert status["prefix_mismatch"] is True


@pytest.mark.parametrize("command", [("copy", "push"), ("sync", "pull"), ("bisync",)])
def test_omitting_scope_does_not_implicitly_use_checkout_links_or_entire_roots(
    command: tuple[str, ...],
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(checkout, monkeypatch)
    assert _run(checkout, "link", "linked") == 0

    def unexpected_rclone(cache: Path) -> Path:
        pytest.fail(f"started rclone at {cache} without an explicit or saved scope")

    monkeypatch.setattr(rclone, "prepare_rclone", unexpected_rclone)
    assert _run(checkout, *command) == 1
    error = capsys.readouterr().err
    assert "No default transfer prefix" in error and "--all" in error


def test_transfer_rejects_a_malformed_default_prefix(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure(checkout, monkeypatch)
    (checkout / ".data-sync" / "prefix").write_text("../outside\n", encoding="utf-8")

    assert _run(checkout, "sync", "push") == 1
    assert "Invalid default transfer prefix" in capsys.readouterr().err


def test_transfer_rejects_combining_a_prefix_with_all(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure(checkout, monkeypatch)

    with pytest.raises(SystemExit, match="2"):
        _run(checkout, "sync", "push", "sample", "--all")
    assert "not allowed with argument" in capsys.readouterr().err


def test_setup_change_allows_replacing_saved_roots(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure(checkout, monkeypatch)
    replacement = checkout.parent / "Other"
    replacement.mkdir()
    monkeypatch.setattr(
        setup, "select_remote_root", lambda *args, **kwargs: "lab:Other"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("change\n../Other\n\n\n"))

    assert _run(checkout, "setup") == 0
    capsys.readouterr()
    assert _run(checkout, "status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["remote_root"] == "lab:Other"
    assert status["labdata"] == str(replacement)


@pytest.mark.parametrize("occupied", ["file", "directory", "wrong link", "broken link"])
def test_link_reports_conflict_without_creating_other_link_or_overwriting_settings(
    occupied: str,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(checkout, monkeypatch)
    assert _run(checkout, "link", "alice/pc1") == 0
    settings = checkout / ".data-sync" / "sync.json"
    saved = settings.read_bytes()
    result, database = checkout / "result", checkout / "Database"
    _remove_data_link(result)
    if occupied == "broken link":
        database.resolve(strict=True).rmdir()
    elif occupied != "wrong link":
        _remove_data_link(database)
        if occupied == "file":
            database.write_text("keep", encoding="utf-8")
        else:
            database.mkdir()
    conflict_id = database.lstat().st_ino
    capsys.readouterr()

    assert _run(checkout, "link", "alice/other") == 1
    error = capsys.readouterr().err
    expected = checkout.parent / "Labdata" / "alice" / "other" / "Database"
    assert str(database) in error and str(expected) in error and occupied in error
    assert not result.exists(follow_symlinks=False)
    assert database.lstat().st_ino == conflict_id
    assert settings.read_bytes() == saved


def test_status_explains_broken_and_non_directory_links(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure(checkout, monkeypatch)
    labdata = checkout.parent / "Labdata"
    missing = labdata / "missing" / "result"
    file = labdata / "not-a-directory"
    file.touch()
    symlink_or_skip(checkout / "result", missing, target_is_directory=True)
    symlink_or_skip(checkout / "Database", file)
    capsys.readouterr()

    assert _run(checkout, "status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["configured"] and not status["bound"] and status["prefix"] is None
    errors = "\n".join(status["binding_errors"])
    assert str(checkout / "result") in errors and "broken link" in errors
    assert str(checkout / "Database") in errors and "non-directory target" in errors


def test_status_reports_link_inspection_error_without_losing_configuration(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure(checkout, monkeypatch)
    link = checkout / "result"
    original_lstat = Path.lstat

    def inaccessible(path: Path) -> os.stat_result:
        if path == link:
            raise PermissionError("link metadata denied")
        return original_lstat(path)

    # Inject a filesystem inspection failure without requiring per-file ACLs.
    monkeypatch.setattr(Path, "lstat", inaccessible)
    capsys.readouterr()

    assert _run(checkout, "status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["configured"] and not status["bound"]
    errors = "\n".join(status["binding_errors"])
    assert str(link) in errors and "link metadata denied" in errors


def test_status_accepts_filesystem_case_aliases_for_both_data_links(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure(checkout, monkeypatch)
    root = (checkout.parent / "Labdata" / "alice").resolve()
    aliases = {root / "result": root / "RESULT", root / "Database": root / "DATABASE"}
    for expected, actual in aliases.items():
        actual.mkdir(parents=True)
        symlink_or_skip(checkout / expected.name, actual, target_is_directory=True)
    if not (root / "result").exists():
        real_stat = Path.stat

        def stat_case_alias(
            path: Path, *, follow_symlinks: bool = True
        ) -> os.stat_result:
            return real_stat(aliases.get(path, path), follow_symlinks=follow_symlinks)

        # Model case-insensitive lookup on filesystems that distinguish case.
        monkeypatch.setattr(Path, "stat", stat_case_alias)
    capsys.readouterr()

    assert _run(checkout, "status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["configured"] and status["bound"] and status["prefix"] == "alice"
    assert not status["binding_errors"]


def test_link_lists_both_conflicts(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (checkout / "result").mkdir()
    (checkout / "Database").write_text("keep", encoding="utf-8")
    _configure(checkout, monkeypatch)

    assert _run(checkout, "link", "alice/pc1") == 1
    error = capsys.readouterr().err
    assert str(checkout / "result") in error and str(checkout / "Database") in error
    assert not (checkout.parent / "Labdata/alice").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Inject a symlink failure on POSIX")
@pytest.mark.parametrize("leaves_directory", [False, True])
def test_link_reports_partial_creation_failure(
    leaves_directory: bool,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = checkout.parent / "Labdata" / "alice" / "pc1"
    failed_link = checkout / "Database"
    original_error = "could not apply directory link tag"
    symlink_to = Path.symlink_to

    def fail_on_database(
        link: Path, target: Path, target_is_directory: bool = False
    ) -> None:
        if link != failed_link:
            symlink_to(link, target, target_is_directory=target_is_directory)
            return
        if leaves_directory:
            link.mkdir()
        raise OSError(original_error)

    _configure(checkout, monkeypatch)
    # The CLI cannot trigger this partial failure on demand; replace the OS effect.
    monkeypatch.setattr(Path, "symlink_to", fail_on_database)

    assert _run(checkout, "link", "alice/pc1") == 1
    error = capsys.readouterr().err
    assert original_error in error
    assert ("before retrying" in error) == leaves_directory
    assert str(failed_link) in error and str(root / "Database") in error
    if leaves_directory:
        assert failed_link.is_dir() and not failed_link.is_symlink()
    else:
        assert not failed_link.exists(follow_symlinks=False)
    assert (checkout / "result").resolve(strict=True) == root / "result"


@pytest.mark.parametrize(
    "labdata",
    ["result", ".", "..", "../alias", "../linked-data", ".data-sync", "../missing"],
)
def test_setup_refuses_unsafe_or_missing_root(
    labdata: str,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if labdata == "../linked-data":
        target = checkout.parent / "linked-data"
        target.mkdir()
        symlink_or_skip(checkout / "result", target, target_is_directory=True)
    else:
        (checkout / "result").mkdir()
    if labdata == "../alias":
        symlink_or_skip(
            checkout.parent / "alias", checkout / "result", target_is_directory=True
        )
    if labdata == ".data-sync":
        (checkout / labdata).mkdir()

    # An invalid explicit root must be rejected before any download or GUI.
    def unexpected_setup(*args: object, **kwargs: object) -> None:
        pytest.fail("entered external setup for an invalid explicit root")

    monkeypatch.setattr(rclone, "prepare_rclone", unexpected_setup)
    monkeypatch.setattr(setup, "select_remote_root", unexpected_setup)
    (checkout.parent / "account" / "rclone.conf").unlink()
    (checkout.parent / "account").rmdir()

    assert _run(checkout, "setup", "--labdata", labdata) == 1
    assert not (checkout.parent / "account").exists()
    expected = "existing directory" if labdata == "../missing" else "overlaps checkout"
    assert expected in capsys.readouterr().err
    assert not (checkout / ".data-sync" / "sync.json").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX reports ELOOP for stat")
def test_setup_surfaces_io_failure_inspecting_checkout_overlap(
    checkout: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = checkout.parent / "Labdata"
    root.mkdir()
    link = checkout / "result"
    symlink_or_skip(link, link, target_is_directory=True)
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))

    assert _run(checkout, "setup", "--labdata", str(root)) == 1
    assert str(link) in capsys.readouterr().err
    assert not (checkout / ".data-sync" / "sync.json").exists()


@pytest.mark.parametrize("reserved", ["result", "Database", ".data-sync"])
def test_transfer_refuses_root_in_actual_checkout_storage(
    reserved: str,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    other_checkout = checkout.parent / "other"
    root = other_checkout / reserved / "data"
    root.mkdir(parents=True)
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n\n"))
    assert _run(checkout, "setup", "--labdata", str(root)) == 0
    # Reusing another checkout's settings must not bypass runtime protection.
    shutil.copytree(
        checkout / ".data-sync", other_checkout / ".data-sync", dirs_exist_ok=True
    )

    assert _run(other_checkout, "copy", "push", "--all") == 1
    assert "overlaps checkout" in capsys.readouterr().err


def test_legacy_settings_require_explicit_setup(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = checkout / ".data-sync" / "sync.json"
    settings.parent.mkdir()
    legacy = json.dumps(
        {
            "version": 2,
            "remote_root": "lab:Data",
            "prefix": "alice/pc1",
            "labdata": str(checkout.parent / "Labdata"),
        }
    )
    settings.write_text(legacy, encoding="utf-8")

    assert _run(checkout, "status", "--json") == 1
    error = capsys.readouterr().err
    assert "run setup again" in error
    assert settings.read_text(encoding="utf-8") == legacy
    assert not (checkout / "result").exists()
    (checkout.parent / "Labdata").mkdir()
    monkeypatch.setattr(sys, "stdin", io.StringIO("../Labdata\n\n\n"))
    assert _run(checkout, "setup") == 0
    assert _run(checkout, "status") == 0
