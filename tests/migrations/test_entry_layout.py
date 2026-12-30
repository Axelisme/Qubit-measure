"""Moving an old entry keeps every byte, and never overwrites a file."""

from pathlib import Path

import pytest

from migrations.entry_layout import main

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


def test_every_argument_is_checked_before_the_first_move(entry: Path) -> None:
    before = _files(entry)

    with pytest.raises(ValueError, match="not a result entry"):
        main([str(entry), str(entry.parent), "--backup", str(entry.parent / "b")])
    with pytest.raises(ValueError, match="outside"):
        main([str(entry), "--backup", str(entry / "backup")])

    assert _files(entry) == before
