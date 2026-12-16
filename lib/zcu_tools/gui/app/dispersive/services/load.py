"""Load one-tone data using the selected predictor's recorded flux frame.

Native arrays share analysis.fluxdep's explicit projection. Snapshot metadata
comes from the same Container and scalar values from the device owner. Labber
and historical native inputs without snapshots require exactly one predictor
device. The caller names the scanned device for either format. Frequencies use GHz.
"""

from __future__ import annotations

import os
from collections.abc import Collection, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.flux import (
    FluxFrame,
    flux_from_device_values,
    require_compatible_device_units,
)
from zcu_tools.analysis.fluxdep import project_native_spectrum
from zcu_tools.analysis.fluxdep.native import project_labber_spectrum
from zcu_tools.analysis.spectrum import SpectrumData, format_rawdata
from zcu_tools.datafile import Container, LabberData, read_spectrum_source
from zcu_tools.device import snapshot_scalar_values
from zcu_tools.experiment.native_persistence import metadata_from_container
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.dispersive.state import (
    DispersiveState,
    FluxoniumInputs,
    OnetoneEntry,
)
from zcu_tools.resources.predictor_file import load_predictor_file
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams


def onetone_source_snapshot(
    source: Container | LabberData, devices: Collection[str]
) -> Mapping[str, Mapping[str, object]] | None:
    """Return the native acquisition snapshot for the given predictor device names.

    Labber and native data without a recorded snapshot return None only for a
    single-device predictor. Otherwise raise ValueError naming the devices.
    Invalid native metadata raises ValueError; a recorded empty snapshot counts.
    """
    snapshot = (
        metadata_from_container(source).device_snapshot
        if isinstance(source, Container) and "metadata" in source.docs
        else None
    )
    _require_snapshot_for_frame(snapshot, devices)
    return snapshot


def _require_snapshot_for_frame(
    snapshot: Mapping[str, Mapping[str, object]] | None, devices: Collection[str]
) -> None:
    if snapshot is None and len(devices) != 1:
        raise ValueError(
            "No device snapshot: predictor must have exactly one device; "
            f"found {list(devices)}"
        )


def _other_device_values(
    frame: FluxFrame, snapshot: Mapping[str, Mapping[str, object]], device: str
) -> dict[str, float]:
    scalars = snapshot_scalar_values(
        snapshot, [name for name in frame.devices if name != device]
    )
    values: dict[str, float] = {}
    for name, scalar in scalars.items():
        require_compatible_device_units(name, scalar.unit, frame.devices[name].unit)
        values[name] = scalar.value
    return values


def _project_flux(
    frame: FluxFrame,
    device: str,
    unit: str,
    dev_values: NDArray[np.float64],
    snapshot: Mapping[str, Mapping[str, object]] | None,
) -> NDArray[np.float64]:
    _require_snapshot_for_frame(snapshot, frame.devices)
    require_compatible_device_units(device, unit, frame.devices[device].unit)
    other = {} if snapshot is None else _other_device_values(frame, snapshot, device)
    return np.array(
        [
            flux_from_device_values(frame, {**other, device: float(value)})
            for value in dev_values
        ],
        dtype=np.float64,
    )


class LoadService:
    """Read predictor and spectrum files; publish only after validation."""

    def __init__(self, state: DispersiveState) -> None:
        self._state = state

    def load_fit_inputs(self, predictor: str) -> None:
        """Read a predictor and reproject an already-loaded one-tone if present.

        The selected device and recorded units must match the projection contract
        used on Load. Invalid inputs leave the entire pipeline intact.
        """
        if not predictor.strip():
            raise ValueError("Choose a predictor JSON path.")
        path = Path(predictor.strip()).expanduser()
        loaded = load_predictor_file(path)
        if not isinstance(loaded.params, FluxoniumParams):
            raise ValueError(f"{path} is not a fluxonium predictor.")
        model = loaded.params.build_predictor()
        onetone = self._state.onetone
        if onetone is not None and onetone.device not in loaded.flux.period:
            raise ValueError(
                f"Loaded one-tone device {onetone.device!r} is not in predictor "
                f"{str(path)!r}; available devices: {list(loaded.flux.period)}"
            )
        if onetone is not None:
            raw = onetone.raw.copy()
            raw["fluxs"] = _project_flux(
                loaded.flux.to_frame(),
                onetone.device,
                onetone.unit,
                raw["dev_values"],
                onetone.device_snapshot,
            )
            onetone = replace(onetone, raw=raw)
        self._state.set_fit_inputs(
            FluxoniumInputs(model.params, loaded.flux),
            predictor=str(path),
            onetone=onetone,
        )

    def load_onetone(
        self,
        filepath: str,
        device: str,
        *,
        transpose_axes: bool = False,
        selection: NativeSpectrumSelection | None = None,
    ) -> str:
        """Read the source, project device values to Phi0, and return its realpath.

        Requires loaded predictor inputs. The stripped device name must occur
        in the predictor. Native selection names the variable and device axis;
        transpose applies only to Labber. Native metadata is read from the same
        Container. Only other predictor devices use snapshot scalars; missing
        names contribute zero. A source without a snapshot requires exactly
        one predictor device. The axis and any used snapshot scalars must be
        compatible with predictor units; no units are converted.
        Invalid choices, metadata, projections or used scalars raise ValueError
        without changing state. I/O errors propagate. No component is read.
        """
        inputs = self._state.fit_inputs
        if inputs is None:
            raise RuntimeError(
                "load the fluxonium fit inputs before a one-tone spectrum"
            )
        frame = inputs.flux.to_frame()
        device = device.strip()
        if device not in frame.devices:
            raise ValueError(
                f"Source device {device!r} is not in predictor flux frame; "
                f"available devices: {list(frame.devices)}"
            )
        name = os.path.realpath(filepath)
        source = read_spectrum_source(name)
        if isinstance(source, Container):
            if selection is None:
                raise ValueError("Native input requires variable and device_axis")
            projected = project_native_spectrum(
                source, variable=selection.variable, device_axis=selection.device_axis
            )
        else:
            try:
                projected = project_labber_spectrum(source, transpose=transpose_axes)
            except ValueError as error:
                raise ValueError(f"{name!r} is not a 2D spectrum: {error}") from error
        unit = projected.unit
        snapshot = onetone_source_snapshot(source, frame.devices)
        dev_values, freqs, signals2d = format_rawdata(
            projected.dev_values, projected.freqs_mhz * 1e6, projected.signals
        )
        dev_values = dev_values.astype(np.float64)
        raw = SpectrumData(
            dev_values=dev_values,
            fluxs=_project_flux(frame, device, unit, dev_values, snapshot),
            freqs=freqs.astype(np.float64),
            signals=signals2d.astype(np.complex128),
        )
        self._state.set_onetone(
            OnetoneEntry(
                name=name, raw=raw, device=device, unit=unit, device_snapshot=snapshot
            )
        )
        return name
