"""Project evidence-backed processed collections and retain only residual HDF5 leaves."""

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepSession,
    FluxdepSpectrum,
    load_fluxdep_session,
    save_fluxdep_session,
)

from .models import KeyMappingItem
from .state import MigrationSession, clear_pending, record_key_mapping, record_pending

SPECTRUM_PATH = Path("data/fluxdep/spectrums.hdf5")
LEGACY_PATH = Path("data/fluxdep/spectrums.legacy.hdf5")


@dataclass
class _Projection:
    """Canonical results, consumed source leaves and located conversion gaps."""

    results: dict[str, FluxdepSpectrum] = field(default_factory=dict)
    datasets: dict[tuple[str, ...], str] = field(default_factory=dict)
    attributes: set[tuple[str, ...]] = field(default_factory=set)
    pending: dict[str, str] = field(default_factory=dict)


def _array(
    group: h5py.Group, name: str, ndim: int, *, finite: bool = True
) -> NDArray[np.float64]:
    item = group.get(name)
    if not isinstance(item, h5py.Dataset):
        raise ValueError(f"Missing dataset {group.name}/{name}")
    value = np.asarray(item[()])
    if value.ndim != ndim or value.dtype.kind not in "iuf":
        raise ValueError(f"{item.name}: expected {ndim}-dimensional numeric values")
    if finite and not np.isfinite(value).all():
        raise ValueError(f"{item.name}: expected finite values for v3 projection")
    return value


def _signals(
    spectrum: h5py.Group, key: str, shape: tuple[int, int], *, old_axes: bool
) -> NDArray[np.complex128]:
    data = spectrum.get(key)
    if not isinstance(data, h5py.Dataset):
        raise ValueError(f"{spectrum.name}/{key}: signals dataset required")
    signals = np.asarray(data[()])
    if signals.ndim != 2 or signals.dtype.kind not in "iufc":
        raise ValueError(f"{data.name}: numeric 2D signals required")
    if old_axes and shape[0] == shape[1]:
        raise ValueError(
            "Square axes lack historical version evidence for signal axis order"
        )
    if old_axes and signals.shape == shape[::-1]:
        # Earlier processing reverses spectrum[:, ::-1] for mAs: frequency-major.
        signals = signals.T
    if signals.shape != shape or not signals.size:
        raise ValueError(
            "Signal axis shape does not match the nonempty historical device/frequency axes"
        )
    if signals.dtype.kind != "c":
        signals = signals.astype(np.result_type(signals.dtype, np.complex64))
    return signals


def _project_group(name: str, group: h5py.Group, plan: _Projection) -> None:
    old_axes = "mA_c" in group
    half_key = (
        "mA_c" if old_axes else "flx_half" if "flx_half" in group else "flux_half"
    )
    period_key = (
        "period"
        if old_axes
        else "flx_period"
        if "flx_period" in group
        else "flux_period"
    )
    int_key = "flx_int" if "flx_int" in group else "flux_int"
    half, period = (
        float(_array(group, half_key, 0)),
        float(_array(group, period_key, 0)),
    )
    if period <= 0:
        raise ValueError(f"{group.name}/{period_key}: positive period required")
    integer = half - period / 2
    if not np.isfinite(integer) or integer == half:
        raise ValueError(f"{group.name}: calibration must give distinct finite lines")
    spectrum, points = group.get("spectrum"), group.get("points")
    if not isinstance(spectrum, h5py.Group) or not isinstance(points, h5py.Group):
        raise ValueError(f"{group.name}: spectrum and points groups required")
    dev_key, freq_key, signal_key = (
        ("mAs", "fpts", "data") if old_axes else ("dev_values", "freqs", "signals")
    )
    dev, freqs = _array(spectrum, dev_key, 1), _array(spectrum, freq_key, 1)
    picked, picked_freqs = _array(points, dev_key, 1), _array(points, freq_key, 1)
    signals = _signals(spectrum, signal_key, (dev.size, freqs.size), old_axes=old_axes)
    if picked.shape != picked_freqs.shape:
        raise ValueError("Picked device/frequency axes must have matching lengths")
    if not old_axes:
        # Require the documented intermediate layout but preserve these original
        # values in the companion: v3 stores neither this line nor reduced flux arrays.
        _array(group, int_key, 0)
        _array(spectrum, "fluxs", 1, finite=False)
        _array(points, "fluxs", 1, finite=False)
    spec_type: object = group.attrs.get("type", "TwoTone")
    if not isinstance(spec_type, str) or spec_type not in ("OneTone", "TwoTone"):
        raise ValueError(f"{group.name}/type: unsupported spectrum type {spec_type!r}")
    plan.results[name] = FluxdepSpectrum(
        spec_type=spec_type,
        device="unnamed_device",
        unit="native",
        dev_values=dev,
        freqs_ghz=freqs,
        signals=signals,
        alignment=FluxdepAlignment(half=half, integer=integer, period=period),
        points=NativePoints(dev_values=picked, freqs=picked_freqs),
    )
    if "type" in group.attrs:
        plan.attributes.add((name, "type"))
    plan.datasets.update(
        {
            (name, half_key): "alignment.half",
            (name, period_key): "alignment.period",
            (name, "spectrum", dev_key): "dev_values",
            (name, "spectrum", freq_key): "freqs_ghz",
            (name, "spectrum", signal_key): "signals",
            (name, "points", dev_key): "points.dev_values",
            (name, "points", freq_key): "points.freqs",
        }
    )


def _plan(source: Path) -> _Projection:
    plan = _Projection()
    with h5py.File(source, "r") as handle:
        for name, item in handle.items():
            if not isinstance(item, h5py.Group):
                continue
            # Unknown groups are unsupported content, not missing conversion evidence.
            if not any(
                key in item
                for key in ("mA_c", "flx_half", "flux_half", "spectrum", "points")
            ):
                continue
            try:
                _project_group(name, item, plan)
            except ValueError as error:
                plan.pending[name] = str(error)
    return plan


def _residual_rows(
    source: Path, plan: _Projection
) -> list[tuple[tuple[str, ...], bool]]:
    rows: list[tuple[tuple[str, ...], bool]] = []

    def visit(group: h5py.Group, keys: tuple[str, ...]) -> None:
        for attr in group.attrs:
            attr_keys = (*keys, str(attr))
            if attr_keys not in plan.attributes:
                rows.append((attr_keys, True))
        for name, item in group.items():
            path = (*keys, name)
            if isinstance(item, h5py.Group):
                if not len(item) and not len(item.attrs):
                    rows.append((path, False))
                visit(item, path)
            elif isinstance(item, h5py.Dataset):
                if path not in plan.datasets:
                    rows.append((path, False))
                for attr in item.attrs:
                    rows.append(((*path, str(attr)), True))

    with h5py.File(source, "r") as handle:
        visit(handle, ())
    return rows


def _write_residual(source: Path, target: Path, plan: _Projection) -> None:
    def copy(group: h5py.Group, output: h5py.Group, keys: tuple[str, ...]) -> None:
        for attr in group.attrs:
            if (*keys, str(attr)) not in plan.attributes:
                output.attrs.create(
                    attr, group.attrs[attr], dtype=group.attrs.get_id(attr).dtype
                )
        for name, item in group.items():
            path = (*keys, name)
            if isinstance(item, h5py.Group):
                child = output.create_group(name)
                copy(item, child, path)
                if (
                    not len(child)
                    and not len(child.attrs)
                    and (len(item) or len(item.attrs))
                ):
                    del output[name]
            elif isinstance(item, h5py.Dataset):
                if path not in plan.datasets:
                    group.copy(item, output, name=name)
                elif len(item.attrs):
                    # A metadata-only group keeps the original path, without dataset data.
                    child = output.create_group(name)
                    for attr in item.attrs:
                        child.attrs.create(
                            attr, item.attrs[attr], dtype=item.attrs.get_id(attr).dtype
                        )

    with h5py.File(source, "r") as handle, h5py.File(target, "x") as output:
        copy(handle, output, ())


def convert_processed_spectrums(session: MigrationSession) -> None:
    """Publish supported processed spectra and residual HDF5 content in the entry.

    session supplies verified legacy roots and publication ownership. Only the
    explicit data/fluxdep/spectrums.hdf5 route is recognized. Historical mA_c,
    period, mAs/fpts/data map without unit scaling; non-square shape uniquely
    selects the two evidenced signal orders. The formal v3 session uses the
    legacy group name, half line and period, with integer inferred from those
    lines' historical half-period separation. Explicit unnamed_device/native
    mark absent instrument metadata. Unused integer and reduced-flux arrays
    stay in the companion. Square old axes stay located pending.
    The v3 session codec writes and validates output. Unmapped data and attributes
    retain hierarchy/values/dtypes in spectrums.legacy.hdf5; consumed datasets with
    attrs become metadata-only groups there. Runtime does not read the companion.
    Dry-run only plans. Resume requires matching ownership and hashes; the
    publication checks the current v3 codec before linking or accepting output.
    Incompatible output raises without publishing or rewriting it.
    """
    report = session.manifest.report
    source = report.source.result_path / SPECTRUM_PATH
    if not source.is_file():
        return
    plan = _plan(source)
    target = report.destination.result_path / SPECTRUM_PATH
    legacy = report.destination.result_path / LEGACY_PATH
    clear_pending(session, source, "processed spectrums")
    if plan.pending:
        reasons = "; ".join(
            f"{name}: {reason}" for name, reason in plan.pending.items()
        )
        record_pending(
            session,
            source,
            "processed spectrums",
            f"{reasons}; original retained at {legacy}",
        )
    rows = _residual_rows(source, plan)
    _report_projection(session, source, target, legacy, plan, rows)
    if plan.results:

        def build(path: Path) -> None:
            save_fluxdep_session(str(path), FluxdepSession(spectrums=plan.results))

        def validate(path: Path) -> None:
            load_fluxdep_session(str(path))

        state = session.publish(
            source, target, operation="spectrums", build=build, validate=validate
        )
        session.completed(state)
    if rows:
        state = session.publish(
            source,
            legacy,
            operation="spectrums_legacy",
            build=lambda path: _write_residual(source, path, plan),
        )
        session.completed(state)


def _report_projection(
    session: MigrationSession,
    source: Path,
    target: Path,
    legacy: Path,
    plan: _Projection,
    rows: list[tuple[tuple[str, ...], bool]],
) -> None:
    for keys, destination in plan.datasets.items():
        reason = (
            "Signal order follows historical axes and shape; no unit scaling"
            if destination == "signals"
            else "Transfer the native value without unit scaling"
        )
        record_key_mapping(
            session,
            KeyMappingItem(
                old_file=source,
                old_key=f"dataset:{keys!r}",
                source_keys=keys,
                new_file=target,
                new_path=f"spectrums[{keys[0]!r}].{destination}",
                action="value",
                reason=reason,
            ),
        )
    for name in plan.results:
        fields = {
            "source": "Retain the legacy group name as the source identity",
            "alignment.integer": "Historical integer line is half minus period / 2",
            "device": "Unrecorded instrument identity: unnamed_device",
            "unit": "Unrecorded instrument unit: native",
        }
        type_keys = (name, "type")
        if type_keys in plan.attributes:
            record_key_mapping(
                session,
                KeyMappingItem(
                    old_file=source,
                    old_key=f"attribute:{type_keys!r}",
                    source_keys=type_keys,
                    new_file=target,
                    new_path=f"spectrums[{name!r}].spec_type",
                    action="value",
                    reason="Retain the recorded spectrum type",
                ),
            )
        else:
            fields["spec_type"] = (
                "Use the historical TwoTone default for unrecorded type"
            )
        for destination, reason in fields.items():
            record_key_mapping(
                session,
                KeyMappingItem(
                    old_file=source,
                    old_key=f"derived:{(name, destination)!r}",
                    source_keys=(name,) if destination == "source" else None,
                    new_file=target,
                    new_path=f"spectrums[{name!r}].{destination}",
                    action="value",
                    reason=reason,
                ),
            )
    for keys, attribute in rows:
        record_key_mapping(
            session,
            KeyMappingItem(
                old_file=source,
                old_key=f"{'attribute' if attribute else 'dataset'}:{keys!r}",
                source_keys=keys,
                new_file=legacy,
                new_path=None,
                destination_keys=keys,
                action="preserved",
                reason="Unconverted original HDF5 attribute"
                if attribute
                else "Unconverted original HDF5 dataset/group",
            ),
        )
