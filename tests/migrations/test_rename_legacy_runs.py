"""CLI contract until the historical import rename tool is retired."""

from pathlib import Path

import h5py
import pytest

from migrations.rename_legacy_runs import main

_FIRST_ID = "20261019T100121Z-9ab245"
_FIRST_NAME = "twotone.flux_dep.freq_20261019T100121Z-9ab245"


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    path = tmp_path / "Database" / "synthetic-entry" / "runs"
    path.mkdir(parents=True)
    return path


def _imported_run(
    runs: Path, run_id: str, experiment: str = "twotone/flux_dep/freq"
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
        handle.create_group("groups/legacy").attrs.update(
            experiment=experiment, run_id=run_id
        )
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
    dangling_conflict = _imported_run(runs, "20261019T100127Z-aaaaaa", "TwoTone/flux")
    dangling_name = "TwoTone.flux_20261019T100127Z-aaaaaa"
    (runs / dangling_name).symlink_to(runs / "missing")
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
        (dangling_conflict, dangling_name),
    ):
        assert any(path.name in line and problem in line for line in diagnostics)
    assert set(runs.iterdir()) == before


def test_apply_stops_on_io_failure_and_retry_renames_only_remaining_runs(
    runs: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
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
    rename = Path.rename
    attempts: list[Path] = []

    def fail_second_rename(source: Path, target: Path) -> Path:
        attempts.append(source)
        if len(attempts) == 2:
            raise OSError("synthetic rename failure")
        return rename(source, target)

    args = [str(runs.parent), "--apply"]
    with monkeypatch.context() as patch:
        # The CLI has no way to inject an I/O error after exactly one successful rename.
        patch.setattr(Path, "rename", fail_second_rename)
        assert main(args) == 2
    completed, failed = attempts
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
    linked_runs = tmp_path / "entry-with-linked-runs"
    linked_runs.mkdir()
    (linked_runs / "runs").symlink_to(no_runs, target_is_directory=True)

    for entry in (
        tmp_path / "missing-entry",
        not_a_directory,
        no_runs,
        runs_file,
        linked_runs,
    ):
        assert main([str(entry)]) == 2
        assert str(entry) in capsys.readouterr().err
