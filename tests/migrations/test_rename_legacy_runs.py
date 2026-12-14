"""CLI contract until the historical import rename tool is retired."""

from pathlib import Path

import h5py
import pytest

from migrations.rename_legacy_runs import main
from tests._filesystem import symlink_or_skip

_FIRST_ID = "20261019T100121Z-9ab245"
_FIRST_NAME = "twotone.flux_dep.freq_20261019T100121Z-9ab245"


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    path = tmp_path / "Database" / "synthetic-entry" / "runs"
    path.mkdir(parents=True)
    return path


def _imported_run(
    runs: Path, run_id: str, experiment: str | bytes = "twotone/flux_dep/freq"
) -> Path:
    directory = runs / run_id
    directory.mkdir()
    with h5py.File(directory / "data.h5", "w") as handle:
        handle.attrs.update(
            format="zcu.container",
            format_version="3.0",
            kind="experiment-run",
            producer="zcu_tools offline historical import",
        )
        handle.create_group("docs")
        handle.create_group("vars").create_dataset("synthetic", data=[1, 2])
        legacy = handle.create_group("groups/legacy")
        legacy.attrs["run_id"] = run_id
        if isinstance(experiment, bytes):
            legacy.attrs.create("experiment", experiment, dtype=f"S{len(experiment)}")
        else:
            legacy.attrs["experiment"] = experiment
    return directory


def test_preview_lists_renames_without_touching_files(
    runs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _imported_run(runs, _FIRST_ID)
    data = source / "data.h5"
    original = data.read_bytes()
    ignored = [
        runs / "historical-figures-1",
        runs / "twotone.flux_dep_Q1_20261019T100121Z-aaaaaa",
        runs / "20261019T100121Z-ABCDEF",
        runs / "20261019T100121Z-abcdef-suffix",
    ]
    for path in ignored:
        path.mkdir()
        (path / "data.h5").write_bytes(b"not an HDF5 file")
    matching_file = runs / "20261019T100121Z-abcdef"
    matching_file.touch()

    assert main([str(runs.parent)]) == 0

    output = capsys.readouterr().out
    assert f"{_FIRST_ID} -> {_FIRST_NAME}" in output
    assert "Total to rename: 1" in output
    assert set(runs.iterdir()) == {source, matching_file, *ignored}
    assert data.read_bytes() == original


def test_abbreviated_apply_is_rejected_without_renaming(runs: Path) -> None:
    source = _imported_run(runs, _FIRST_ID)

    with pytest.raises(SystemExit) as failure:
        main([str(runs.parent), "--a"])

    assert failure.value.code == 2
    assert set(runs.iterdir()) == {source}


@pytest.mark.parametrize("flags", [[], ["--apply"]], ids=["preview", "apply"])
def test_invalid_candidates_and_existing_destinations_reject_whole_batch(
    runs: Path, capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    _imported_run(runs, _FIRST_ID)
    extra = _imported_run(runs, "20261019T100122Z-aaaaaa")
    (extra / "figure.png").touch()
    wrong_attrs = _imported_run(runs, "20261019T100123Z-aaaaaa")
    with h5py.File(wrong_attrs / "data.h5", "r+") as handle:
        handle.attrs["producer"] = "other writer"
        handle["groups/legacy"].attrs["run_id"] = "other run"
    blank = _imported_run(runs, "20261019T100124Z-aaaaaa", "")
    unreadable = runs / "20261019T100125Z-aaaaaa"
    unreadable.mkdir()
    (unreadable / "data.h5").write_bytes(b"not an HDF5 file")
    conflict = _imported_run(runs, "20261019T100126Z-aaaaaa", "TwoTone/flux")
    conflicting_name = "TwoTone.flux_20261019T100126Z-aaaaaa"
    (runs / conflicting_name).mkdir()
    before = set(runs.iterdir())

    assert main([str(runs.parent), *flags]) == 1

    diagnostics = capsys.readouterr().err.splitlines()
    for path, problem in (
        (extra, "data.h5"),
        (wrong_attrs, "producer"),
        (wrong_attrs, "run_id"),
        (blank, "experiment"),
        (unreadable, "data.h5"),
        (conflict, conflicting_name),
    ):
        assert any(path.name in line and problem in line for line in diagnostics)
    assert set(runs.iterdir()) == before


def test_dangling_destination_link_rejects_whole_batch(
    runs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    valid = _imported_run(runs, _FIRST_ID)
    conflict = _imported_run(runs, "20261019T100127Z-aaaaaa", "TwoTone/flux")
    link = runs / "TwoTone.flux_20261019T100127Z-aaaaaa"
    missing = runs / "missing"
    symlink_or_skip(link, missing, target_is_directory=True)

    assert main([str(runs.parent), "--apply"]) == 1

    error = capsys.readouterr().err
    assert str(conflict) in error and link.name in error
    assert set(runs.iterdir()) == {valid, conflict, link}
    assert link.readlink() == missing


def test_destination_io_error_keeps_other_problems_for_the_same_run(
    runs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experiment = "x" * 4096
    run_id = "20261019T100122Z-aaaaaa"
    destination = runs / f"{experiment}_{run_id}"
    try:
        destination.lstat()
    except FileNotFoundError:
        pytest.skip("Filesystem does not report an error for an overlong destination")
    except OSError as error:
        destination_error = error.strerror
    else:
        pytest.fail("Unexpected file at the proposed destination")
    assert destination_error

    valid = _imported_run(runs, _FIRST_ID)
    invalid = _imported_run(runs, run_id, experiment)
    (invalid / "figure.png").touch()
    with h5py.File(invalid / "data.h5", "r+") as handle:
        handle.attrs["producer"] = "other writer"
        handle["groups/legacy"].attrs["run_id"] = "other run"

    assert main([str(runs.parent), "--apply"]) == 1

    diagnostics = capsys.readouterr().err.splitlines()
    for problem in (destination_error, "expected only data.h5", "producer", "run_id"):
        assert any(
            line.startswith(f"{invalid}: ") and problem in line for line in diagnostics
        ), problem
    assert set(runs.iterdir()) == {valid, invalid}


@pytest.mark.parametrize(
    "experiment",
    [r"twotone\flux", "C:twotone", b"two\x00tone"],
    ids=["backslash", "drive-prefix", "nul"],
)
def test_unsafe_save_stem_rejects_whole_batch(
    runs: Path, capsys: pytest.CaptureFixture[str], experiment: str | bytes
) -> None:
    valid = _imported_run(runs, _FIRST_ID)
    invalid = _imported_run(runs, "20261019T100122Z-aaaaaa", experiment)

    assert main([str(runs.parent), "--apply"]) == 1

    diagnostics = capsys.readouterr().err.splitlines()
    assert any(
        line.startswith(f"{invalid}: invalid save stem:") for line in diagnostics
    )
    assert set(runs.iterdir()) == {valid, invalid}


def test_apply_stops_on_io_failure_and_retry_renames_only_remaining_runs(
    runs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = {
        _imported_run(runs, _FIRST_ID): _FIRST_NAME,
        _imported_run(
            runs, "20261019T100122Z-aaaaaa", "TwoTone/flux"
        ): "TwoTone.flux_20261019T100122Z-aaaaaa",
        _imported_run(
            runs,
            "20261019T100123Z-bbbbbb",
            "overnight/t1_with_tone_0.025/e_populations",
        ): "overnight.t1_with_tone_0.025.e_populations_20261019T100123Z-bbbbbb",
    }
    original = {
        source: ((source / "data.h5").stat().st_ino, (source / "data.h5").read_bytes())
        for source in sources
    }
    completed, failed, _ = sources

    def rename_with_io_failure(source: Path, target: Path) -> Path:
        if source == failed:
            raise OSError("synthetic rename failure")
        return source.rename(target)

    args = [str(runs.parent), "--apply"]
    assert main(args, rename_run=rename_with_io_failure) == 2
    partial = capsys.readouterr()
    assert f"{completed.name} -> {sources[completed]}" in partial.out
    assert failed.name in partial.err and sources[failed] in partial.err
    assert "synthetic rename failure" in partial.err
    remaining = set(sources) - {completed}
    assert set(runs.iterdir()) == {runs / sources[completed], *remaining}

    assert main(args) == 0
    output = capsys.readouterr().out
    assert completed.name not in output
    for source in remaining:
        assert f"{source.name} -> {sources[source]}" in output
    assert set(runs.iterdir()) == {runs / name for name in sources.values()}
    for source, name in sources.items():
        data = runs / name / "data.h5"
        assert (data.stat().st_ino, data.read_bytes()) == original[source]

    assert main(args) == 0
    assert "No run directories to rename" in capsys.readouterr().out


def test_input_must_be_a_directory_with_its_own_runs_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    not_a_directory = tmp_path / "entry-file"
    not_a_directory.touch()
    no_runs = tmp_path / "entry-without-runs"
    no_runs.mkdir()
    runs_file = tmp_path / "entry-with-runs-file"
    runs_file.mkdir()
    (runs_file / "runs").touch()

    for entry in (tmp_path / "missing-entry", not_a_directory, no_runs, runs_file):
        assert main([str(entry)]) == 2
        assert str(entry) in capsys.readouterr().err


def test_runs_directory_must_not_be_a_symlink(
    runs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _imported_run(runs, _FIRST_ID)
    linked_entry = tmp_path / "entry-with-linked-runs"
    linked_entry.mkdir()
    symlink_or_skip(linked_entry / "runs", runs, target_is_directory=True)

    assert main([str(linked_entry), "--apply"]) == 2

    assert str(linked_entry) in capsys.readouterr().err
    assert set(runs.iterdir()) == {source}
