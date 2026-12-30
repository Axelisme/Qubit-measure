"""Moving an old entry keeps every byte, and never overwrites a file."""

import shutil
from pathlib import Path

import pytest

from migrations.backup import keep_copy
from migrations.entry_layout import main
from tests._filesystem import symlink_or_skip

EVENT = "042a3a8f-88e5-4ebf-a32f-d7fe846ca2d6"
MOVED = {
    "predictors/Q1.json": "analysis/predictors/Q1.json",
    "dispersive/Q1.json": "analysis/dispersive/Q1.json",
    "t1_curve/Q1.json": "analysis/t1_curve/Q1.json",
    "fast_drag_designs/a.json": "analysis/fast_drag_designs/a.json",
    "records/components/Q1.jsonl": "samples/Q1.jsonl",
    "records/migration-report.json": "records/import/migration-report.json",
    "records/historical-import.jsonl": "records/import/historical-import.jsonl",
}
STAYING = (
    "parameters.yaml",
    "points/bias/parameters.yaml",
    "samples/Q2.jsonl",
    "records/ledger.jsonl",
    f"records/{EVENT}.json",
    "figures/old.png",
)


@pytest.fixture
def entry(tmp_path: Path) -> Path:
    root = tmp_path / "result" / "Q12_2D[8]--Q1"
    for name in (*MOVED, *STAYING):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"content of {name}")
    return root


def _files(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): p.read_text() for p in root.rglob("*") if p.is_file()
    }


def test_preview_lists_the_moves_and_changes_nothing(
    entry: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _files(entry)

    assert main([str(entry)]) == 0

    report = capsys.readouterr().out
    assert report.count("movable: ") == len(MOVED)
    assert _files(entry) == before


def test_files_move_with_their_content_and_a_backup(entry: Path) -> None:
    before = _files(entry)
    backup = entry.parents[1] / "backup"

    assert main([str(entry), "--backup", str(backup)]) == 0

    assert _files(entry) == {MOVED.get(name, name): before[name] for name in before}
    assert _files(backup / entry.name) == {name: before[name] for name in MOVED}
    assert not (entry / "predictors").exists()
    assert not (entry / "records/components").exists()


def test_an_item_outside_the_layout_is_reported_and_left(
    entry: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(entry), "--backup", str(entry.parents[1] / "backup")]) == 0

    kept = [x for x in capsys.readouterr().out.splitlines() if x.startswith("kept: ")]
    assert kept == [f"kept: {entry / 'figures'}"]


def test_an_existing_destination_is_not_overwritten(
    entry: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    newer = entry / "samples/Q1.jsonl"
    newer.write_text("newer rows")
    backup = entry.parents[1] / "backup"

    assert main([str(entry), "--backup", str(backup)]) == 1

    assert f"failed: {entry / 'records/components/Q1.jsonl'}" in capsys.readouterr().out
    assert newer.read_text() == "newer rows"
    assert (entry / "records/components/Q1.jsonl").is_file()
    assert (entry / "analysis/predictors/Q1.json").is_file()


def test_a_rerun_finishes_an_interrupted_move(entry: Path) -> None:
    backup = entry.parents[1] / "backup"
    before = _files(entry)
    copied = backup / entry.name / "predictors/Q1.json"
    copied.parent.mkdir(parents=True)
    copied.write_text(before["predictors/Q1.json"])

    assert main([str(entry), "--backup", str(backup)]) == 0
    moved = _files(entry)
    assert main([str(entry), "--backup", str(backup)]) == 0

    assert (
        _files(entry)
        == moved
        == {MOVED.get(name, name): before[name] for name in before}
    )


def test_a_different_backup_stops_only_its_own_file(entry: Path) -> None:
    kept = entry.parents[1] / "backup" / entry.name / "predictors/Q1.json"
    kept.parent.mkdir(parents=True)
    kept.write_text("another entry's file")

    assert main([str(entry), "--backup", str(entry.parents[1] / "backup")]) == 1

    assert kept.read_text() == "another entry's file"
    assert (entry / "predictors/Q1.json").is_file()
    assert (entry / "analysis/dispersive/Q1.json").is_file()


def test_an_interrupted_copy_does_not_block_the_rerun(
    entry: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, kept = entry / "predictors/Q1.json", entry.parents[1] / "backup/Q1.json"

    def stop_halfway(source: Path, destination: Path) -> None:
        Path(destination).write_bytes(Path(source).read_bytes()[:3])
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copy2", stop_halfway)
        with pytest.raises(KeyboardInterrupt):
            keep_copy(path, kept)
    keep_copy(path, kept)

    assert kept.read_bytes() == path.read_bytes()
    assert list(kept.parent.iterdir()) == [kept]


@pytest.mark.parametrize("link", ["predictors", "predictors/Q3.json", "records"])
def test_a_link_and_its_target_stay_and_are_reported(
    entry: Path, capsys: pytest.CaptureFixture[str], link: str
) -> None:
    path, shared = entry / link, entry.parents[1] / "shared"
    if path.exists():
        path.rename(shared)
    else:
        shared.write_text("shared")
    symlink_or_skip(path, shared, target_is_directory=shared.is_dir())
    before = _files(shared) if shared.is_dir() else shared.read_text()

    assert main([str(entry), "--backup", str(entry.parents[1] / "backup")]) == 1

    assert f"failed: {path}" in capsys.readouterr().out
    assert path.is_symlink()
    assert (_files(shared) if shared.is_dir() else shared.read_text()) == before
    assert (entry / "analysis/dispersive/Q1.json").is_file()


def test_a_broken_link_at_the_destination_is_not_replaced(entry: Path) -> None:
    destination = entry / "samples/Q1.jsonl"
    symlink_or_skip(destination, entry / "missing.jsonl")

    assert main([str(entry), "--backup", str(entry.parents[1] / "backup")]) == 1

    assert destination.is_symlink()
    assert (entry / "records/components/Q1.jsonl").is_file()


def test_a_folder_that_cannot_be_cleaned_up_does_not_hide_the_moves(
    entry: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(path: Path) -> None:
        raise PermissionError(f"cannot remove {path}")

    monkeypatch.setattr(Path, "rmdir", refuse)

    assert main([str(entry), "--backup", str(entry.parents[1] / "backup")]) == 1

    report = capsys.readouterr().out
    assert report.count("moved: ") == len(MOVED)
    assert f"failed: {entry / 'predictors'}" in report


def test_the_backup_uses_the_entry_name_for_a_relative_argument(
    entry: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(entry / "points")
    backup = entry.parents[1] / "safe/backup"

    assert main(["..", "--backup", str(backup)]) == 0

    assert (backup / entry.name / "predictors/Q1.json").is_file()
    assert [path.name for path in backup.parent.iterdir()] == ["backup"]


def test_every_argument_is_checked_before_the_first_move(entry: Path) -> None:
    namesake = entry.parents[1] / "other" / entry.name
    shutil.copytree(entry, namesake)
    before = _files(entry)

    with pytest.raises(ValueError, match="not a result entry"):
        main([str(entry), str(entry.parent), "--backup", str(entry.parent / "b")])
    with pytest.raises(ValueError, match="outside"):
        main([str(entry), "--backup", str(entry / "backup")])
    with pytest.raises(ValueError, match="same name"):
        main([str(entry), str(namesake), "--backup", str(entry.parents[1] / "b")])

    assert _files(entry) == before
