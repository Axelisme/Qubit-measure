"""Explicit, read-only-by-default upgrade of legacy processed spectra to v3."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import tempfile
from collections.abc import Sequence
from numbers import Integral, Real
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
from numpy.typing import NDArray
from pydantic import TypeAdapter
from zcu_tools.analysis.flux import DevicePeriod, FluxFrame, device_value_at_flux
from zcu_tools.analysis.fluxdep.models import DeviceSnapshotValue, NativePoints
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepSession,
    FluxdepSpectrum,
    load_fluxdep_session,
    save_fluxdep_session,
)
from zcu_tools.resources.upgrade_backup import upgrade_backup_path

_FORMAT = "zcu.fluxdep-spectrums"


def _group(parent: h5py.Group, name: str) -> h5py.Group:
    group = parent[name]
    if not isinstance(group, h5py.Group):
        raise ValueError(f"Expected group at {parent.name}/{name}")
    return group


def _dataset(parent: h5py.Group, name: str) -> h5py.Dataset:
    dataset = parent[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"Expected dataset at {parent.name}/{name}")
    return dataset


def _number(value: object, location: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"Expected finite scalar number at {location}")
    return float(value)


def _text(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty string at {location}")
    return value


def _spec_type(group: h5py.Group) -> Literal["OneTone", "TwoTone"]:
    value = _text(group.attrs.get("type", "TwoTone"), f"{group.name}/type")
    if value not in ("OneTone", "TwoTone"):
        raise ValueError(f"{group.name}/type: unsupported spectrum type {value!r}")
    return value


def _snapshot(group: h5py.Group) -> dict[str, DeviceSnapshotValue]:
    readings: dict[str, DeviceSnapshotValue] = {}
    for device, dataset in group.items():
        location = f"{group.name}/{device}"
        if not isinstance(dataset, h5py.Dataset):
            raise ValueError(f"Expected dataset at {location}")
        readings[device] = DeviceSnapshotValue(
            value=_number(dataset[()], location),
            unit=_text(dataset.attrs["unit"], f"{location}/unit"),
        )
    return readings


def _alignment(
    group: h5py.Group, version: int | None, device: str, unit: str
) -> FluxdepAlignment:
    if version == 2:
        offset = _number(group.attrs["offset"], f"{group.name}/offset")
        period = _number(group.attrs["period"], f"{group.name}/period")
        frame = FluxFrame(offset=offset, devices={device: DevicePeriod(period, unit)})
        return FluxdepAlignment(
            half=device_value_at_flux(frame, {}, device_name=device, flux=0.5),
            integer=device_value_at_flux(frame, {}, device_name=device, flux=0.0),
            period=period,
        )
    half = _number(_dataset(group, "flux_half")[()], f"{group.name}/flux_half")
    period = _number(_dataset(group, "flux_period")[()], f"{group.name}/flux_period")
    # The unversioned upgrade used half and period, not the stored integer line.
    _number(_dataset(group, "flux_int")[()], f"{group.name}/flux_int")
    if period == 0:
        raise ValueError(f"{group.name}/flux_period: zero period")
    return FluxdepAlignment(half=half, integer=half - period / 2, period=period)


def _vector(group: h5py.Group, name: str) -> NDArray[np.float64]:
    dataset = _dataset(group, name)
    values = np.asarray(dataset[()])
    if (
        values.ndim != 1
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{dataset.name}: expected a finite numeric vector")
    return values


def _read_scan(group: h5py.Group, version: int | None) -> FluxdepSpectrum:
    device, unit = "unnamed_device", "native"
    if version == 2:
        device = _text(group.attrs["device"], f"{group.name}/device")
        unit = _text(group.attrs["unit"], f"{group.name}/unit")
    spectrum = _group(group, "spectrum")
    points = _group(group, "points")
    # Fluxs was required in the old files, but v3 derives flux from native values.
    _dataset(spectrum, "fluxs")
    _dataset(points, "fluxs")
    dev, freqs = _vector(spectrum, "dev_values"), _vector(spectrum, "freqs")
    picked, picked_freqs = _vector(points, "dev_values"), _vector(points, "freqs")
    data = _dataset(spectrum, "signals")
    signals = np.asarray(data[()])
    if (
        signals.dtype.kind not in "iufc"
        or signals.shape != (dev.size, freqs.size)
        or not signals.size
    ):
        raise ValueError(
            f"{data.name}: expected numeric signals matching the nonempty native axes"
        )
    if picked.shape != picked_freqs.shape:
        raise ValueError(f"{points.name}: device values and frequencies must match")
    if signals.dtype.kind != "c":
        signals = signals.astype(np.result_type(signals.dtype, np.complex64))
    return FluxdepSpectrum(
        spec_type=_spec_type(group),
        device=device,
        unit=unit,
        dev_values=dev,
        freqs_ghz=freqs,
        signals=signals,
        alignment=_alignment(group, version, device, unit),
        points=NativePoints(dev_values=picked, freqs=picked_freqs),
        device_snapshot=_snapshot(_group(group, "device_snapshot"))
        if "device_snapshot" in group
        else None,
    )


def _version(handle: h5py.File) -> int | None:
    if "format" not in handle.attrs and "version" not in handle.attrs:
        return None
    version: object = handle.attrs.get("version")
    marker: object = handle.attrs.get("format")
    if (
        isinstance(marker, str)
        and marker == _FORMAT
        and isinstance(version, Integral)
        and version in (2, 3)
    ):
        return int(version)
    raise ValueError("unsupported spectrum format/version")


def _apply(path: Path, session: FluxdepSession, backup: Path) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    candidate = Path(temporary)
    try:
        save_fluxdep_session(str(candidate), session, replace=True)
        load_fluxdep_session(str(candidate))
        shutil.copymode(path, candidate)
        backup.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as source, backup.open("xb") as target:
            shutil.copyfileobj(source, target)
        print(f"{path}: backup: {backup}")
        os.replace(candidate, path)
    finally:
        candidate.unlink(missing_ok=True)
    print(f"{path}: applied")


def _upgrade(path: Path, *, apply: bool, backup_root: Path | None) -> None:
    spectrums: dict[str, FluxdepSpectrum] = {}
    with h5py.File(path, "r") as handle:
        version = _version(handle)
        if version == 3:
            load_fluxdep_session(str(path))
            print(f"{path}: skipped (already v3)")
            return
        for name, group in handle.items():
            if not isinstance(group, h5py.Group):
                raise ValueError(f"Expected spectrum group at /{name}")
            spectrums[name] = _read_scan(group, version)
    print(f"{path}: {'v2' if version == 2 else 'unversioned'} -> v3")
    for name, scan in spectrums.items():
        print(
            f"  /{name}: source={name!r}, type={scan.spec_type}, device={scan.device}, unit={scan.unit}"
        )
        if (alignment := scan.alignment) is not None:
            print(
                f"    alignment: half={alignment.half}, integer={alignment.integer}, period={alignment.period}"
            )
    if not apply:
        print(f"{path}: dry-run")
        return
    _apply(
        path,
        FluxdepSession(spectrums=spectrums),
        upgrade_backup_path(path, backup_root=backup_root),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Preview exact unversioned or v2 HDF5 paths; --apply upgrades them to v3.

    None reads process arguments. Dry-run creates no files. Apply validates
    a sibling candidate, saves an exclusive original-bytes .bak under the
    external project sibling root (or --backup-root override), then atomically
    replaces the source. Stop other writers before applying. Unlocated projects
    require the override; unsafe destinations reject before writes. Existing v3
    files are validated and skipped without backup. Rejected files stay unchanged;
    processing continues and returns 1 on any rejection, otherwise 0. Invalid
    arguments raise argparse SystemExit(2).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--backup-root", type=Path, help="override external backup root"
    )
    options = parser.parse_args(argv)
    paths = TypeAdapter(list[Path]).validate_python(options.paths)
    apply = TypeAdapter(bool).validate_python(options.apply)
    backup_root = TypeAdapter(Path | None).validate_python(options.backup_root)
    failed = False
    for path in paths:
        try:
            _upgrade(path, apply=apply, backup_root=backup_root)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"{path}: rejected\n  failed checks: {error}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
