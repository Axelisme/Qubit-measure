"""The converter replaces only runs that the current program reads back."""

import os
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.datafile import Axis, Variable, load
from zcu_tools.experiment import CfgUnavailableWarning, load_run

from migrations.native_v3_to_v4 import convert_file, convert_tree, main
from tests.migrations._native_v3 import write_v3_run
from zcu_lab.v2.twotone.reset.rabi_check.core import RabiCheckExp
from zcu_lab.v2.twotone.time_domain.t1.core import T1Exp

SIGNAL = np.array([1 + 2j, 3 - 4j, 5j])
MTIME = 1_700_000_000


def _t1(path: Path) -> Path:
    time = Axis("Time", "s", np.array([1e-6, 2e-6, 3e-6]))
    variables = {"data": Variable(SIGNAL, (time,), "a.u.")}
    write_v3_run(path, "twotone/ge/t1", variables)
    os.utime(path, (MTIME, MTIME))
    return path


def _mean_only_amp_rabi(path: Path) -> Path:
    gain = Axis("Gain", "", np.array([0.1, 0.2, 0.3]))
    variables = {"data": Variable(SIGNAL, (gain,), "a.u.")}
    return write_v3_run(path, "twotone/ge/rabi_gain", variables)


def _files(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_preview_checks_every_run_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _t1(tmp_path / "a/data.h5")
    refused = _mean_only_amp_rabi(tmp_path / "b/data.h5")
    before = _files(tmp_path)

    assert main([str(tmp_path)]) == 1

    report = capsys.readouterr().out
    assert "convertible: 1" in report
    assert "failed: 1" in report
    assert f"{refused}: ValueError: twotone/ge/rabi_gain" in report
    assert _files(tmp_path) == before


def test_backup_keeps_each_source_and_the_current_load_reads_the_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, backup = tmp_path / "runs", tmp_path / "backup"
    path = _t1(root / "a/data.h5")
    before = _files(root)

    assert main([str(root), "--backup", str(backup)]) == 0

    with pytest.warns(CfgUnavailableWarning):
        record, snapshot = load_run(path, spec=T1Exp.RUN_SPEC)
    np.testing.assert_allclose(record.result.times, [1.0, 2.0, 3.0], rtol=1e-15)
    np.testing.assert_array_equal(record.result.signals, SIGNAL)
    assert snapshot.entry_name == "entry"
    assert load(path).docs["cfg"]["values"] == {"removed_field": 1}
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
    refused = _mean_only_amp_rabi(root / "a/data.h5")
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

    with pytest.warns(CfgUnavailableWarning):
        record, _ = load_run(tmp_path / "v4.h5", spec=RabiCheckExp.RUN_SPEC)
    np.testing.assert_array_equal(record.result.signals[:2], values)
    assert np.isnan(record.result.signals[2]).all()


def test_content_without_a_declaration_is_refused(tmp_path: Path) -> None:
    time = Axis("Time", "s", np.array([1e-6, 2e-6, 3e-6]))
    signal = Variable(SIGNAL, (time,), "a.u.")
    source = write_v3_run(
        tmp_path / "v3.h5", "twotone/ge/t1", {"data": signal, "extra": signal}
    )
    with pytest.raises(ValueError, match=r"without a declaration: \['extra'\]"):
        convert_file(source, tmp_path / "v4.h5")
    assert not (tmp_path / "v4.h5").exists()
