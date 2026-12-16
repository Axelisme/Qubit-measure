"""Read and write self-contained fluxdep analysis sessions (ADR-0072)."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

import h5py
import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.cross_selection import (
    validate_min_distance,
    validate_region_mask,
)
from zcu_tools.analysis.fluxdep.line_state import require_distinct_lines
from zcu_tools.analysis.fluxdep.models import DeviceSnapshotValue, NativePoints
from zcu_tools.analysis.fluxdep.onetone import OneTonePickState
from zcu_tools.utils import atomic_replace

from . import _fluxdep_hdf5 as hdf
from . import _fluxdep_picker_file as picker
from . import _fluxdep_search_file as search_file
from ._fluxdep_picker_file import FluxdepTwoTonePick as FluxdepTwoTonePick
from ._fluxdep_search_file import FluxdepFit as FluxdepFit
from ._fluxdep_search_file import FluxdepSearchPoints as FluxdepSearchPoints
from ._fluxdep_search_file import FluxdepSearchSettings as FluxdepSearchSettings

_FORMAT = "zcu.fluxdep-spectrums"
_VERSION = 3


@dataclass(frozen=True, kw_only=True)
class FluxdepAlignment:
    """Published half and integer lines in native units and signed span per Φ0.

    The lines must be finite and distinct and period must be finite and nonzero.
    Booleans are not numeric alignment values.
    source is the full identity of the independent aligned scan followed by this
    scan, or None for independent alignment.
    """

    half: float
    integer: float
    period: float
    source: str | None = None


@dataclass(frozen=True, kw_only=True)
class FluxdepSpectrum:
    """One scan: device-major IQ, native sweep values and GHz frequencies.

    spec_type identifies the picker. device is the scanned instrument and unit is
    the native sweep unit. Optional alignment and points are published results;
    None means unpublished, and paired empty point arrays mean zero picks.
    flux_jump marks a jump from the previous scan in save order, even before
    alignment. device_snapshot maps every recorded numeric device to its value
    and unit; None is unrecorded and an empty dict is recorded but empty.
    onetone or twotone optionally captures the corresponding published picker
    settings. region_mask is the independent Filter mask in the raw signal
    shape, where True retains a cell; None means Filter has not published it.
    Axes accept integer or floating dtypes, and signals accept complex dtypes.
    Arrays are not copied at construction; session I/O preserves these dtypes.
    """

    spec_type: Literal["OneTone", "TwoTone"]
    device: str
    unit: str
    dev_values: NDArray[np.integer | np.floating]
    freqs_ghz: NDArray[np.integer | np.floating]
    signals: NDArray[np.complexfloating]
    alignment: FluxdepAlignment | None = None
    points: NativePoints | None = None
    flux_jump: bool = False
    device_snapshot: dict[str, DeviceSnapshotValue] | None = None
    onetone: OneTonePickState | None = None
    twotone: FluxdepTwoTonePick | None = None
    region_mask: NDArray[np.bool_] | None = None


@dataclass(frozen=True, kw_only=True)
class FluxdepSession:
    """Fluxdep work keyed by full source identity in insertion order.

    Source strings identify spectra; Save and Open never access those paths.
    min_distance is Filter's finite nonnegative distance in normalized joint
    coordinates. search_points gives the actual reduced-flux/GHz cloud supplied
    to Search. search_settings holds the currently entered valid Search inputs,
    whether or not Search has run. fit holds the current fit, even if it was
    computed using older inputs. Any unpublished result or absent setting is None.
    """

    spectrums: dict[str, FluxdepSpectrum]
    min_distance: float | None = None
    search_points: FluxdepSearchPoints | None = None
    search_settings: FluxdepSearchSettings | None = None
    fit: FluxdepFit | None = None


def _alignment_values(
    half: object, integer: object, period: object, location: str
) -> tuple[float, float, float]:
    half_value = hdf.number(half, f"{location}/half")
    integer_value = hdf.number(integer, f"{location}/integer")
    period_value = hdf.number(period, f"{location}/period")
    require_distinct_lines(half_value, integer_value)
    if period_value == 0:
        raise ValueError(f"{location}/period must not be zero")
    return half_value, integer_value, period_value


def _write_alignment(group: h5py.Group, alignment: FluxdepAlignment, unit: str) -> None:
    # Validate the decoded values, but preserve the caller's numeric attr dtypes.
    _alignment_values(
        alignment.half, alignment.integer, alignment.period, f"{group.name}"
    )
    group.attrs["unit"] = unit
    group.attrs["half"] = alignment.half
    group.attrs["integer"] = alignment.integer
    group.attrs["period"] = alignment.period
    if alignment.source is not None:
        group.attrs["source"] = hdf.text(alignment.source, f"{group.name}/source")


def _read_alignment(group: h5py.Group, unit: str) -> FluxdepAlignment:
    hdf.require_unit(group, unit)
    half, integer, period = _alignment_values(
        group.attrs["half"],
        group.attrs["integer"],
        group.attrs["period"],
        f"{group.name}",
    )
    return FluxdepAlignment(
        half=half,
        integer=integer,
        period=period,
        source=hdf.text(group.attrs["source"], f"{group.name}/source")
        if "source" in group.attrs
        else None,
    )


def _write_snapshot(
    group: h5py.Group, snapshot: dict[str, DeviceSnapshotValue]
) -> None:
    for index, (device, reading) in enumerate(snapshot.items()):
        # Prefix the label and store the exact name separately, as for spectrum sources.
        label = device.replace("/", "_")
        value = group.create_dataset(f"{index:02d}_{label}", data=reading["value"])
        value.attrs["device"] = device
        value.attrs["unit"] = reading["unit"]


def _read_snapshot(group: h5py.Group) -> dict[str, DeviceSnapshotValue]:
    snapshot: dict[str, DeviceSnapshotValue] = {}
    for name in sorted(group.keys()):
        item = hdf.dataset(group, name)
        field = f"{group.name}/{name}"
        device = hdf.text(item.attrs["device"], f"{field}/device")
        if device in snapshot:
            raise ValueError(f"{group.name}: duplicate snapshot device {device!r}")
        snapshot[device] = DeviceSnapshotValue(
            value=hdf.number(item[()], field),
            unit=hdf.text(item.attrs["unit"], f"{field}/unit"),
        )
    return snapshot


def _validate_publications(scan: FluxdepSpectrum) -> None:
    if scan.points is not None:
        dev_values = hdf.require_finite_vector(
            scan.points["dev_values"], "points/dev_values"
        )
        freqs = hdf.require_finite_vector(scan.points["freqs"], "points/freqs_ghz")
        if dev_values.shape != freqs.shape:
            raise ValueError(
                "points: device values and frequencies must have the same shape"
            )
    hdf.boolean(scan.flux_jump, "flux_jump")
    if scan.device_snapshot is not None:
        for device, snapshot in scan.device_snapshot.items():
            hdf.text(device, "snapshot/device")
            hdf.number(snapshot["value"], f"snapshot/{device}")
            hdf.text(snapshot["unit"], f"snapshot/{device}/unit")


def _spectrum_type(value: object) -> Literal["OneTone", "TwoTone"]:
    kind = hdf.text(value, "spec_type")
    if kind not in ("OneTone", "TwoTone"):
        raise ValueError(f"unknown spectrum type: {kind!r}")
    return kind


def _validate_grid(scan: FluxdepSpectrum) -> None:
    _spectrum_type(scan.spec_type)
    hdf.text(scan.device, "device")
    hdf.text(scan.unit, "unit")
    dev = hdf.require_finite_vector(scan.dev_values, "spectrum/dev_values")
    freqs = hdf.require_finite_vector(scan.freqs_ghz, "spectrum/freqs_ghz")
    signals = hdf.require_array(scan.signals, "c", 2, "spectrum/signals")
    if signals.shape != (dev.size, freqs.size) or 0 in signals.shape:
        raise ValueError(
            "spectrum/signals shape must match the nonempty device and frequency axes"
        )


def _validate_alignment_links(scans: dict[str, FluxdepSpectrum]) -> None:
    for source, scan in scans.items():
        if scan.alignment is None or (anchor := scan.alignment.source) is None:
            continue
        reference = scans.get(anchor)
        if (
            reference is None
            or reference.alignment is None
            or reference.alignment.source is not None
        ):
            raise ValueError(
                f"{source!r}: alignment source {anchor!r} must be an independently aligned spectrum"
            )


def _validate_masks_and_pickers(scan: FluxdepSpectrum) -> None:
    shape = scan.signals.shape
    if scan.region_mask is not None:
        validate_region_mask(scan.region_mask, shape)
    if scan.twotone is not None:
        if scan.spec_type != "TwoTone":
            raise ValueError("twotone picker requires a TwoTone spectrum")
        validate_region_mask(scan.twotone.mask, shape)
    if scan.onetone is not None:
        if scan.spec_type != "OneTone":
            raise ValueError("onetone picker requires a OneTone spectrum")
        if (
            scan.onetone.peak_indices
            and scan.onetone.peak_indices[-1] >= scan.dev_values.size
        ):
            raise ValueError("onetone peak index outside the device axis")


def _write_spectrum(group: h5py.Group, source: str, scan: FluxdepSpectrum) -> None:
    _validate_grid(scan)
    _validate_publications(scan)
    _validate_masks_and_pickers(scan)
    group.attrs["source"] = source
    group.attrs["spec_type"] = scan.spec_type
    group.attrs["device"] = scan.device
    group.attrs["flux_jump"] = scan.flux_jump
    raw = group.create_group("spectrum")
    hdf.write_array(raw, "dev_values", scan.dev_values, scan.unit)
    hdf.write_array(raw, "freqs_ghz", scan.freqs_ghz, "GHz")
    raw.create_dataset("signals", data=scan.signals)
    if scan.alignment is not None:
        _write_alignment(group.create_group("alignment"), scan.alignment, scan.unit)
    if scan.points is not None:
        points = group.create_group("points")
        hdf.write_array(points, "dev_values", scan.points["dev_values"], scan.unit)
        hdf.write_array(points, "freqs_ghz", scan.points["freqs"], "GHz")
    if scan.device_snapshot is not None:
        _write_snapshot(group.create_group("device_snapshot"), scan.device_snapshot)
    if scan.onetone is not None:
        picker.write_onetone(group.create_group("onetone"), scan.onetone)
    if scan.twotone is not None:
        picker.write_twotone(group.create_group("twotone"), scan.twotone)
    if scan.region_mask is not None:
        group.create_dataset("region_mask", data=scan.region_mask)


def _read_spectrum(group: h5py.Group) -> FluxdepSpectrum:
    spec_type = _spectrum_type(group.attrs["spec_type"])
    raw = hdf.group(group, "spectrum")
    dev = hdf.dataset(raw, "dev_values")
    unit = hdf.text(dev.attrs["unit"], f"{dev.name}/unit")
    points = None
    if "points" in group:
        stored = hdf.group(group, "points")
        points = NativePoints(
            dev_values=hdf.read_array(stored, "dev_values", "iuf", 1, unit=unit),
            freqs=hdf.read_array(stored, "freqs_ghz", "iuf", 1, unit="GHz"),
        )
    scan = FluxdepSpectrum(
        spec_type=spec_type,
        device=hdf.text(group.attrs["device"], f"{group.name}/device"),
        unit=unit,
        dev_values=hdf.require_array(dev[()], "iuf", 1, f"{raw.name}/dev_values"),
        freqs_ghz=hdf.read_array(raw, "freqs_ghz", "iuf", 1, unit="GHz"),
        signals=hdf.read_array(raw, "signals", "c", 2),
        alignment=_read_alignment(hdf.group(group, "alignment"), unit)
        if "alignment" in group
        else None,
        flux_jump=hdf.boolean(
            group.attrs.get("flux_jump", False), f"{group.name}/flux_jump"
        ),
        points=points,
        device_snapshot=_read_snapshot(hdf.group(group, "device_snapshot"))
        if "device_snapshot" in group
        else None,
        onetone=picker.read_onetone(hdf.group(group, "onetone"))
        if "onetone" in group
        else None,
        twotone=picker.read_twotone(hdf.group(group, "twotone"))
        if "twotone" in group
        else None,
        region_mask=hdf.read_array(group, "region_mask", "b", 2)
        if "region_mask" in group
        else None,
    )
    _validate_grid(scan)
    _validate_publications(scan)
    _validate_masks_and_pickers(scan)
    return scan


def _label(source: str) -> str:
    path = PurePosixPath(source.replace("\\", "/"))
    return (path.parent.name if path.name == "data.h5" else path.name) or "data.h5"


def _write_analysis(group: h5py.Group, session: FluxdepSession) -> None:
    if session.min_distance is not None or session.search_points is not None:
        selection = group.create_group("selection")
        if session.min_distance is not None:
            validate_min_distance(session.min_distance)
            selection.attrs["min_distance"] = session.min_distance
        if session.search_points is not None:
            search_file.write_cloud(
                selection.create_group("search_points"), session.search_points
            )
    if session.search_settings is not None:
        search_file.write_settings(
            group.create_group("search_settings"), session.search_settings
        )
    if session.fit is not None:
        search_file.write_fit(group.create_group("fit"), session.fit)


def _read_analysis(
    group: h5py.Group, scans: dict[str, FluxdepSpectrum]
) -> FluxdepSession:
    min_distance = None
    search_points = None
    if "selection" in group:
        selection = hdf.group(group, "selection")
        min_distance = hdf.read_optional_number(selection, "min_distance")
        if min_distance is not None:
            validate_min_distance(min_distance)
        if "search_points" in selection:
            search_points = search_file.read_cloud(
                hdf.group(selection, "search_points")
            )
    return FluxdepSession(
        spectrums=scans,
        min_distance=min_distance,
        search_points=search_points,
        search_settings=search_file.read_settings(hdf.group(group, "search_settings"))
        if "search_settings" in group
        else None,
        fit=search_file.read_fit(hdf.group(group, "fit")) if "fit" in group else None,
    )


def _write_session(path: Path, session: FluxdepSession) -> None:
    _validate_alignment_links(session.spectrums)
    with h5py.File(path, "w") as handle:
        handle.attrs["format"] = _FORMAT
        handle.attrs["version"] = _VERSION
        spectrums = handle.create_group("spectrums")
        width = max(2, len(str(len(session.spectrums) - 1)))
        for index, (source, scan) in enumerate(session.spectrums.items()):
            name = f"{index:0{width}d}_{_label(hdf.text(source, 'source'))}"
            _write_spectrum(spectrums.create_group(name), source, scan)
        _write_analysis(handle, session)


def save_fluxdep_session(
    path: str, session: FluxdepSession, *, replace: bool = False
) -> None:
    """Write session as spectrums v3 at the exact path, whose parent must exist.

    Publish only after closing a complete sibling temporary file. An existing
    path raises FileExistsError unless replace=True; explicitly replacing it is
    atomic. Invalid session data raises ValueError. Write failures propagate
    without modifying the destination, and the temporary file is removed.
    """
    destination = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".tmp", delete=False
        ) as file:
            temporary = Path(file.name)
        _write_session(temporary, session)
        if replace:
            atomic_replace(temporary, destination)
        else:
            # A file that appeared after Save began must not be clobbered either.
            destination.hardlink_to(temporary)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_fluxdep_session(path: str) -> FluxdepSession:
    """Open path as spectrums v3 and return detached arrays in save order.

    Unsupported or malformed HDF5 content raises ValueError. An inaccessible or
    unreadable file raises OSError. No source data or search database is opened.
    """
    with h5py.File(path, "r") as handle:
        try:
            if (
                handle.attrs.get("format") != _FORMAT
                or hdf.integer(handle.attrs.get("version"), "version") != _VERSION
            ):
                raise ValueError(f"expected {_FORMAT} version {_VERSION}")
            scans: dict[str, FluxdepSpectrum] = {}
            stored = hdf.group(handle, "spectrums")
            for name in sorted(stored):
                group = hdf.group(stored, name)
                source = hdf.text(group.attrs["source"], f"{group.name}/source")
                if source in scans:
                    raise ValueError(f"duplicate spectrum source {source!r}")
                scans[source] = _read_spectrum(group)
            _validate_alignment_links(scans)
            return _read_analysis(handle, scans)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path}: invalid fluxdep session: {exc}") from exc
