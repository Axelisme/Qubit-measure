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
    # The CLI cannot supply an offline binary for the download/bootstrap step.
    monkeypatch.setattr(rclone, "prepare_rclone", lambda cache: cache / "rclone")
    # The CLI cannot submit a selection in place of the external browser picker.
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
def test_setup_links_and_saves_prefix_without_overwriting_existing_data(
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
    setup_input = "\nalice/pc1\n" if use_flag else f"{labdata}\n\nalice/pc1\n"
    monkeypatch.setattr(sys, "stdin", io.StringIO(setup_input))

    assert _run(checkout, *args) == 0
    assert (checkout / "Database" / "existing").read_text(encoding="utf-8") == "keep"
    links = [checkout / "result", checkout / "Database"]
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
    assert status["configured"]
    assert status["prefix"] == "alice/pc1"
    assert status["labdata"] == str(root.parent.parent)
    assert status["remote_root"] == "lab:Data"


def test_setup_retries_undecodable_terminal_path_without_reopening_picker(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = checkout.parent / "量測資料"
    root.mkdir()
    select_remote = Mock(return_value="lab:Data")
    # CLI output does not show how many times the external picker opened.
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

    # The saved settings cannot show whether external binary preparation ran.
    monkeypatch.setattr(rclone, "prepare_rclone", unexpected_rclone)
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n\n"))

    assert _run(checkout, "setup") == 0
    output = capsys.readouterr().out
    assert "lab:Data" in output
    assert str(checkout.parent / "Labdata") in output
    assert settings.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("command", [("setup", "--prefix"), ("link",)])
def test_setting_prefix_links_and_saves_without_rewriting_roots_or_starting_rclone(
    command: tuple[str, ...],
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(checkout, monkeypatch)
    settings = checkout / ".data-sync" / "sync.json"
    saved_roots = settings.read_bytes()
    account = checkout.parent / "account" / "rclone.conf"
    if command == ("link",):
        account.unlink()

    def unexpected_rclone(cache: Path) -> Path:
        pytest.fail(f"started rclone at {cache} to link the checkout")

    # The resulting links cannot show if external binary preparation ran.
    monkeypatch.setattr(rclone, "prepare_rclone", unexpected_rclone)
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    assert _run(checkout, *command, "preferred/run") == 0
    assert settings.read_bytes() == saved_roots
    expected = checkout.parent / "Labdata/preferred/run"
    for name in ("result", "Database"):
        link = checkout / name
        assert link.resolve(strict=True) == expected / name
        _remove_data_link(link)
    account.touch()
    capsys.readouterr()

    assert _run(checkout, "status", "--json") == 0
    assert json.loads(capsys.readouterr().out)["prefix"] == "preferred/run"


@pytest.mark.parametrize("command", [("copy", "push"), ("sync", "pull"), ("bisync",)])
def test_omitting_scope_does_not_implicitly_use_checkout_links_or_entire_roots(
    command: tuple[str, ...],
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(checkout, monkeypatch)
    assert _run(checkout, "link", "linked") == 0
    (checkout / ".data-sync" / "prefix").unlink(missing_ok=True)

    def unexpected_rclone(cache: Path) -> Path:
        pytest.fail(f"started rclone at {cache} without an explicit or saved scope")

    # An error alone cannot show if the CLI first prepared the external binary.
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


@pytest.mark.parametrize("has_prefix", [False, True])
def test_setup_changes_roots_only_when_the_kept_prefix_can_use_them(
    has_prefix: bool,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure(checkout, monkeypatch)
    if has_prefix:
        assert _run(checkout, "link", "first") == 0
    replacement = checkout.parent / "Other"
    replacement.mkdir()
    # The changed cloud root comes from the browser picker, not stdin or CLI flags.
    monkeypatch.setattr(
        setup, "select_remote_root", lambda *args, **kwargs: "lab:Other"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("change\n../Other\n\n\n"))

    assert _run(checkout, "setup") == int(has_prefix)
    output = capsys.readouterr()
    if has_prefix:
        assert "wrong link" in output.err
    assert _run(checkout, "status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["prefix"] == ("first" if has_prefix else None)
    assert status["remote_root"] == ("lab:Data" if has_prefix else "lab:Other")
    assert status["labdata"] == str(
        checkout.parent / "Labdata" if has_prefix else replacement
    )


@pytest.mark.parametrize("occupied", ["file", "directory", "wrong link", "broken link"])
@pytest.mark.parametrize("command", [("setup", "--prefix"), ("link",)])
def test_conflicting_links_preserve_existing_locations_and_settings(
    command: tuple[str, ...],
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

    assert _run(checkout, *command, "alice/other") == 1
    error = capsys.readouterr().err
    expected = checkout.parent / "Labdata" / "alice" / "other" / "Database"
    assert str(database) in error and str(expected) in error and occupied in error
    assert not result.exists(follow_symlinks=False)
    assert database.lstat().st_ino == conflict_id
    assert settings.read_bytes() == saved
    assert _run(checkout, "status", "--json") == 0
    assert json.loads(capsys.readouterr().out)["prefix"] == "alice/pc1"


def test_status_reads_saved_prefix_without_inspecting_checkout_links(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _configure(checkout, monkeypatch)
    assert _run(checkout, "link", "alice/pc1") == 0
    (checkout / "Database").resolve(strict=True).rmdir()
    original_lstat = Path.lstat
    data_paths = {checkout / "result", checkout / "Database"}

    def refuse_link_inspection(path: Path) -> os.stat_result:
        if path in data_paths:
            pytest.fail(f"status inspected checkout link {path}")
        return original_lstat(path)

    # Output alone cannot show whether status looked at the filesystem links.
    monkeypatch.setattr(Path, "lstat", refuse_link_inspection)
    capsys.readouterr()

    assert _run(checkout, "status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["configured"]
    assert status["prefix"] == "alice/pc1"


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
    assert _run(checkout, "status", "--json") == 0
    assert json.loads(capsys.readouterr().out)["prefix"] is None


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

    # The exit and saved files cannot show if external bootstrap or a browser started.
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
