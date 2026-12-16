"""Load one-tone data using the selected predictor's recorded flux frame.

Native arrays share analysis.fluxdep's explicit projection. Snapshot metadata
comes from the same Container and scalar values from the device owner. Labber
and historical native inputs without snapshots require exactly one predictor
device. The caller names the scanned device for either format. Frequencies use GHz.
"""

from __future__ import annotations

import os
from collections.abc import Collection, Mapping

import numpy as np

from zcu_tools.analysis.flux import (
    FluxFrame,
    flux_from_device_values,
    require_matching_device_unit,
)
from zcu_tools.analysis.fluxdep import project_native_spectrum
from zcu_tools.analysis.fluxdep.native import project_labber_spectrum
from zcu_tools.analysis.spectrum import SpectrumData, format_rawdata
from zcu_tools.datafile import Container, LabberData, read_spectrum_source
from zcu_tools.device import snapshot_scalar_values
from zcu_tools.experiment.native_persistence import metadata_from_container
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.dispersive.state import DispersiveState, OnetoneEntry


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
    if snapshot is None and len(devices) != 1:
        raise ValueError(
            "No device snapshot: predictor must have exactly one device; "
            f"found {list(devices)}"
        )
    return snapshot


def _other_device_values(
    frame: FluxFrame, snapshot: Mapping[str, Mapping[str, object]], device: str
) -> dict[str, float]:
    scalars = snapshot_scalar_values(
        snapshot, [name for name in frame.devices if name != device]
    )
    values: dict[str, float] = {}
    for name, scalar in scalars.items():
        require_matching_device_unit(name, scalar.unit, frame.devices[name].unit)
        values[name] = scalar.value
    return values


class LoadService:
    """Read one spectrum and publish only after successful projection."""

    def __init__(self, state: DispersiveState) -> None:
        self._state = state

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
        one predictor device. The native axis and any used snapshot scalars
        must match predictor units; Labber axes are not checked.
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
        if isinstance(source, Container):
            require_matching_device_unit(device, unit, frame.devices[device].unit)
        values = (
            {} if snapshot is None else _other_device_values(frame, snapshot, device)
        )
        dev_values, freqs, signals2d = format_rawdata(
            projected.dev_values, projected.freqs_mhz * 1e6, projected.signals
        )
        fluxs = np.array(
            [
                flux_from_device_values(frame, {**values, device: float(value)})
                for value in dev_values
            ]
        )
        raw = SpectrumData(
            dev_values=dev_values.astype(np.float64),
            fluxs=fluxs,
            freqs=freqs.astype(np.float64),
            signals=signals2d.astype(np.complex128),
        )
        self._state.set_onetone(
            OnetoneEntry(name=name, raw=raw, device=device, unit=unit)
        )
        return name
