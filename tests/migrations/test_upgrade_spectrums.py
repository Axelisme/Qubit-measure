"""Public in-process upgrade command behavior for legacy spectrum collections."""

from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepSession,
    load_fluxdep_session,
    save_fluxdep_session,
)

from migrations.upgrade_spectrums import main


@pytest.fixture
def legacy_spectrums(tmp_path):
    path = tmp_path / "project" / "result" / "entry" / "spectrums.hdf5"
    path.parent.mkdir(parents=True)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("scan.with.dots")
        group.attrs["type"] = "OneTone"
        group.create_dataset("flux_half", data=0.25)
        group.create_dataset("flux_int", data=999.0)
        group.create_dataset("flux_period", data=-2.0)
        spect = group.create_group("spectrum")
        spect.create_dataset("dev_values", data=[0.0, 1.0])
        spect.create_dataset("fluxs", data=[0.625, 0.125])
        spect.create_dataset("freqs", data=[4.0])
        spect.create_dataset("signals", data=np.array([[1j], [2j]]))
        points = group.create_group("points")
        for name, values in (
            ("dev_values", [1.0]),
            ("fluxs", [0.125]),
            ("freqs", [4.0]),
        ):
            points.create_dataset(name, data=values)
    return path


@pytest.fixture
def v2_copy(tmp_path: Path) -> Path:
    saved = tmp_path / "saved-v2.hdf5"
    with h5py.File(saved, "w", track_order=True) as handle:
        handle.attrs.update(format="zcu.fluxdep-spectrums", version=2)
        group = handle.create_group("scan.with.dots")
        group.attrs.update(offset=0.625, period=-2.0, device="coil", unit="mA")
        signals = np.array([[1j, 2j], [3j, 4j]], dtype=np.complex64)
        group["spectrum/dev_values"] = np.array([1, 0], dtype=np.int16)
        group["spectrum/freqs"] = np.array([4, 5], dtype=np.float32)
        group["spectrum/signals"] = signals
        group["spectrum/fluxs"] = [0.125, 0.625]
        group["points/dev_values"] = [0.25]
        group["points/freqs"] = [5.0]
        group["points/fluxs"] = [0.5]
        snapshot = group.create_dataset("device_snapshot/bias", data=0.125)
        snapshot.attrs["unit"] = "V"
        handle.copy(group, "a-second-scan")
        second = handle["a-second-scan"]
        assert isinstance(second, h5py.Group)
        second.attrs["type"] = "OneTone"
        del second["device_snapshot/bias"]
        del second["points"]
        for field in ("dev_values", "freqs", "fluxs"):
            second[f"points/{field}"] = np.array([], dtype=np.float64)
    path = tmp_path / "work" / "spectrums.hdf5"
    path.parent.mkdir()
    return Path(shutil.copyfile(saved, path))


def test_v2_copy_previews_then_upgrades_to_self_contained_v3(
    v2_copy: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original = v2_copy.read_bytes()
    archive = tmp_path / "archive"
    before = set(tmp_path.rglob("*"))
    args = [str(v2_copy), "--backup-root", str(archive)]
    assert main(args) == 0
    preview = capsys.readouterr().out
    assert "dry-run" in preview and "v2 -> v3" in preview
    assert "scan.with.dots" in preview
    assert v2_copy.read_bytes() == original
    assert set(tmp_path.rglob("*")) == before

    assert main([*args, "--apply"]) == 0
    assert "applied" in capsys.readouterr().out
    (backup,) = archive.glob("*.bak")
    assert backup.read_bytes() == original
    assert (tmp_path / "saved-v2.hdf5").read_bytes() == original
    session = load_fluxdep_session(str(v2_copy))
    assert list(session.spectrums) == ["scan.with.dots", "a-second-scan"]
    first, second = session.spectrums.values()
    assert (first.spec_type, first.device, first.unit) == ("TwoTone", "coil", "mA")
    assert first.alignment is not None
    assert (first.alignment.half, first.alignment.integer, first.alignment.period) == (
        0.25,
        1.25,
        -2.0,
    )
    assert first.alignment.source is None
    assert not first.flux_jump
    assert first.device_snapshot == {"bias": {"value": 0.125, "unit": "V"}}
    np.testing.assert_array_equal(first.dev_values, [1, 0])
    np.testing.assert_array_equal(first.freqs_ghz, [4, 5])
    np.testing.assert_array_equal(first.signals, [[1j, 2j], [3j, 4j]])
    assert first.dev_values.dtype == np.dtype("int16")
    assert first.freqs_ghz.dtype == np.dtype("float32")
    assert first.signals.dtype == np.dtype("complex64")
    assert first.points is not None
    np.testing.assert_array_equal(first.points["dev_values"], [0.25])
    np.testing.assert_array_equal(first.points["freqs"], [5.0])
    assert second.spec_type == "OneTone"
    assert second.device_snapshot == {}
    assert second.points is not None and second.points["dev_values"].size == 0
    assert first.twotone is second.onetone is first.region_mask is None
    assert session.search_settings is session.search_points is session.fit is None


def test_preview_then_apply_preserves_arrays_and_backs_up_original_bytes(
    legacy_spectrums, capsys
):
    path = legacy_spectrums
    original = path.read_bytes()
    assert main([str(path)]) == 0
    preview = capsys.readouterr().out
    assert "dry-run" in preview
    assert "unversioned -> v3" in preview
    assert "scan.with.dots" in preview
    assert path.read_bytes() == original
    assert list(path.parent.glob("*.bak")) == []

    assert main([str(path), "--apply"]) == 0
    report = capsys.readouterr().out
    assert "applied" in report
    backup_dir = path.parents[2].with_name("project-backup") / "result" / "entry"
    backups = list(backup_dir.glob("*.bak"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == original
    result = load_fluxdep_session(str(path)).spectrums["scan.with.dots"]
    assert result.alignment is not None
    assert (
        result.alignment.half,
        result.alignment.integer,
        result.alignment.period,
    ) == (0.25, 1.25, -2.0)
    assert (result.device, result.unit, result.spec_type) == (
        "unnamed_device",
        "native",
        "OneTone",
    )
    assert result.device_snapshot is None
    assert result.points is not None
    np.testing.assert_array_equal(result.points["dev_values"], [1.0])
    np.testing.assert_array_equal(result.points["freqs"], [4.0])
    np.testing.assert_array_equal(result.signals, [[1j], [2j]])
    upgraded = path.read_bytes()
    assert main([str(path), "--apply"]) == 0
    assert "skipped" in capsys.readouterr().out
    assert path.read_bytes() == upgraded
    assert list(backup_dir.glob("*.bak")) == backups
    assert list(path.parent.iterdir()) == [path]
    path.write_bytes(backups[0].read_bytes())
    assert path.read_bytes() == original


def test_standalone_requires_external_override_before_writing(
    legacy_spectrums, tmp_path, capsys
):
    source_dir = tmp_path / "standalone"
    source_dir.mkdir()
    path = source_dir / "spectrums.hdf5"
    legacy_spectrums.replace(path)
    original = path.read_bytes()
    before = set(tmp_path.rglob("*"))
    assert main([str(path)]) == 0
    assert main([str(path), "--apply"]) == 1
    assert "--backup-root" in capsys.readouterr().out
    assert (
        main([str(path), "--apply", "--backup-root", str(source_dir / "backups")]) == 1
    )
    assert set(tmp_path.rglob("*")) == before
    assert path.read_bytes() == original
    backup_root = tmp_path / "archive"
    assert main([str(path), "--apply", "--backup-root", str(backup_root)]) == 0
    (backup,) = backup_root.glob("spectrums.hdf5.*.bak")
    path.write_bytes(backup.read_bytes())
    assert path.read_bytes() == original


def test_apply_rejects_invalid_candidate_and_continues_to_skip_valid_v3(
    legacy_spectrums: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Finite old calibration whose half and inferred integer round to one line.
    with h5py.File(legacy_spectrums, "r+") as handle:
        half = handle["scan.with.dots/flux_half"]
        assert isinstance(half, h5py.Dataset)
        half[()] = 1e20
    original = legacy_spectrums.read_bytes()
    current = tmp_path / "current.hdf5"
    save_fluxdep_session(str(current), FluxdepSession(spectrums={}))
    current_bytes = current.read_bytes()
    bad_header = tmp_path / "not-a-session.hdf5"
    with h5py.File(bad_header, "x") as handle:
        handle.attrs.update(format="zcu.fluxdep-spectrums", version=3)
    bad_bytes = bad_header.read_bytes()
    before = set(tmp_path.rglob("*"))

    assert main([str(legacy_spectrums), str(bad_header), str(current), "--apply"]) == 1
    report = capsys.readouterr().out
    assert f"{legacy_spectrums}: rejected" in report
    assert f"{bad_header}: rejected" in report
    assert f"{current}: skipped (already v3)" in report
    assert legacy_spectrums.read_bytes() == original
    assert bad_header.read_bytes() == bad_bytes
    assert current.read_bytes() == current_bytes
    assert set(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("period", [0.0, float("nan")])
def test_invalid_source_is_rejected_without_mutation_or_backup(
    legacy_spectrums, period, capsys
):
    with h5py.File(legacy_spectrums, "r+") as handle:
        dataset = handle["scan.with.dots/flux_period"]
        assert isinstance(dataset, h5py.Dataset)
        dataset[()] = period
    original = legacy_spectrums.read_bytes()
    assert main([str(legacy_spectrums), "--apply"]) == 1
    assert "rejected" in capsys.readouterr().out
    assert legacy_spectrums.read_bytes() == original
    assert list(legacy_spectrums.parent.glob("*.bak")) == []
