"""The converter replaces only runs that the current program reads back."""

import os
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.datafile import Axis, ContainerAttrs, Variable, load
from zcu_tools.datafile.container_models import Container

from migrations.container_v3 import save as save_v3
from migrations.native_v3_to_v4 import convert_file, convert_tree, main
from tests.migrations._native_v3 import write_v3_run

SIGNAL = np.array([1 + 2j, 3 - 4j, 5j])
MTIME = 1_700_000_000


def _t1(path: Path) -> Path:
    time = Axis("Time", "s", np.array([1e-6, 2e-6, 3e-6]))
    variables = {"data": Variable(SIGNAL, (time,), "a.u.")}
    write_v3_run(path, "twotone/ge/t1", variables)
    os.utime(path, (MTIME, MTIME))
    return path


def _unknown_experiment(path: Path) -> Path:
    gain = Axis("Gain", "", np.array([0.1, 0.2, 0.3]))
    variables = {"data": Variable(SIGNAL, (gain,), "a.u.")}
    return write_v3_run(path, "TimeDomain/amp_rabi", variables)


def _files(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_preview_checks_every_run_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _t1(tmp_path / "a/data.h5")
    refused = _unknown_experiment(tmp_path / "b/data.h5")
    before = _files(tmp_path)

    assert main([str(tmp_path)]) == 1

    report = capsys.readouterr().out
    assert "convertible: 1" in report
    assert "failed: 1" in report
    assert f"{refused}: ValueError: no major 3 declaration" in report
    assert _files(tmp_path) == before


def test_backup_keeps_each_source_and_its_run_becomes_major_4(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, backup = tmp_path / "runs", tmp_path / "backup"
    path = _t1(root / "a/data.h5")
    before = _files(root)

    assert main([str(root), "--backup", str(backup)]) == 0

    run = load(path)
    assert run.attrs.format_version == "4.0"
    seconds = run.vars["Time"].values.astype(np.float64)
    np.testing.assert_allclose(seconds, [1e-6, 2e-6, 3e-6], rtol=1e-15)
    np.testing.assert_array_equal(run.vars["Signal"].values, SIGNAL)
    assert run.docs["metadata"]["experiment"] == "twotone/ge/t1"
    assert run.docs["cfg"]["values"] == {"removed_field": 1}
    assert path.stat().st_mtime == MTIME
    assert _files(backup) == before
    assert _files(root).keys() == before.keys()

    converted = _files(root)
    assert main([str(root), "--backup", str(backup)]) == 0
    assert "skipped: 1" in capsys.readouterr().out
    assert _files(root) == converted
    assert _files(backup) == before


def test_a_run_that_cannot_be_converted_does_not_stop_the_others(
    tmp_path: Path,
) -> None:
    root, backup = tmp_path / "runs", tmp_path / "backup"
    refused = _unknown_experiment(root / "a/data.h5")
    converted = _t1(root / "b/data.h5")
    original = refused.read_bytes()

    statuses = {o.path: o.status for o in convert_tree(root, backup)}

    assert statuses == {refused: "failed", converted: "converted"}
    assert refused.read_bytes() == original
    assert not (backup / "a").exists()


def test_a_different_backup_or_a_large_file_leaves_the_source(tmp_path: Path) -> None:
    root, backup = tmp_path / "runs", tmp_path / "backup"
    path = _t1(root / "a/data.h5")
    before = _files(root)
    (backup / "a").mkdir(parents=True)
    (backup / "a/data.h5").write_bytes(b"another run")

    (conflict,) = convert_tree(root, backup)
    (large,) = convert_tree(root, None, max_bytes=path.stat().st_size - 1)

    assert conflict.status == large.status == "failed"
    assert conflict.reason is not None and "differs from" in conflict.reason
    assert _files(root) == before
    with pytest.raises(ValueError, match="outside the converted tree"):
        convert_tree(root, root / "backup")


def test_two_reset_branches_leave_the_third_unmeasured(tmp_path: Path) -> None:
    axes = (
        Axis("Reset", "None", np.array([0.0, 1.0])),
        Axis("Amplitude", "a.u.", np.array([0.1, 0.2, 0.3])),
    )
    values = np.stack([SIGNAL, 2 * SIGNAL])
    variables = {"data": Variable(values, axes, "a.u.")}
    source = write_v3_run(tmp_path / "v3.h5", "twotone/reset/rabi_check", variables)

    convert_file(source, tmp_path / "v4.h5")

    signal = load(tmp_path / "v4.h5").vars["Average IQ"].values
    np.testing.assert_array_equal(signal[:2], values)
    assert np.isnan(signal[2]).all()


def test_content_without_a_declaration_is_refused(tmp_path: Path) -> None:
    time = Axis("Time", "s", np.array([1e-6, 2e-6, 3e-6]))
    signal = Variable(SIGNAL, (time,), "a.u.")
    source = write_v3_run(
        tmp_path / "v3.h5", "twotone/ge/t1", {"data": signal, "extra": signal}
    )
    with pytest.raises(ValueError, match=r"without a declaration: \['extra'\]"):
        convert_file(source, tmp_path / "v4.h5")
    assert not (tmp_path / "v4.h5").exists()


GAIN = Axis("Gain", "", np.array([0.1, 0.2, 0.3]))


def test_mean_only_amp_rabi_becomes_one_marked_shot_per_measured_gain(
    tmp_path: Path,
) -> None:
    mean = np.array([1.5 + 2j, np.nan + 1j * np.nan, 3 - 4j])
    variables = {"data": Variable(mean, (GAIN,), "a.u.")}
    source = write_v3_run(tmp_path / "v3.h5", "twotone/ge/rabi_gain", variables)

    convert_file(source, tmp_path / "v4.h5")

    run = load(tmp_path / "v4.h5")
    np.testing.assert_array_equal(run.vars["Gain"].values, GAIN.values)
    # One shot at 1.5 + 2j and one at 3 - 4j; the columns are 1, I, Q, I², IQ, Q².
    np.testing.assert_array_equal(
        run.vars["IQ sums"].values,
        [[1, 1.5, 2, 2.25, 3, 4], [np.nan] * 6, [1, 3, -4, 9, -12, 16]],
    )
    assert run.docs["native_v3_to_v4"]["placeholder_shot_count"] == 1


def test_amp_rabi_with_shot_sums_keeps_them_unless_the_mean_disagrees(
    tmp_path: Path,
) -> None:
    # Two shots per gain at mean ± (1 + 1j).
    i, q = np.real(SIGNAL), np.imag(SIGNAL)
    ones = np.ones(3)
    sums = 2 * np.stack([ones, i, q, i**2 + 1, i * q + 1, q**2 + 1], axis=-1)
    moments = Variable(sums, (GAIN, Axis("Moment", "", np.arange(6))), "")

    def source(name: str, mean: np.ndarray) -> Path:
        variables = {"data": Variable(mean, (GAIN,), "a.u."), "iq_moments": moments}
        return write_v3_run(tmp_path / name, "twotone/ge/rabi_gain", variables)

    convert_file(source("same.h5", SIGNAL), tmp_path / "v4.h5")

    run = load(tmp_path / "v4.h5")
    np.testing.assert_array_equal(run.vars["IQ sums"].values, sums)
    assert "native_v3_to_v4" not in run.docs
    with pytest.raises(ValueError, match="does not match the mean of /vars/iq_moments"):
        convert_file(source("other.h5", SIGNAL + 0.01), tmp_path / "other-v4.h5")


def test_a_file_without_metadata_is_reported_as_failed(tmp_path: Path) -> None:
    time = Axis("Time", "s", np.array([1e-6, 2e-6, 3e-6]))
    bare = Container(
        vars={"data": Variable(SIGNAL, (time,), "a.u.")},
        docs={},
        groups={},
        attrs=ContainerAttrs("3.0", "tests", None, {}),
    )
    (tmp_path / "a").mkdir()
    save_v3(tmp_path / "a/data.h5", bare)
    _t1(tmp_path / "b/data.h5")

    missing, converted = convert_tree(tmp_path, None)

    assert missing.reason is not None and "metadata" in missing.reason
    assert converted.status == "convertible"


def test_a_rerun_replaces_the_unfinished_output_of_a_killed_run(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    path = _t1(root / "data.h5")
    path.with_name("data.h5.v4").write_bytes(b"unfinished")

    (outcome,) = convert_tree(root, tmp_path / "backup")

    assert outcome.status == "converted"
    assert _files(root).keys() == {Path("data.h5")}
