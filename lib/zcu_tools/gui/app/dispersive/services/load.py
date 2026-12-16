"""Load one-tone data using the selected predictor's recorded flux frame.

Native arrays share analysis.fluxdep's explicit projection. Snapshot metadata
comes from the same Container and scalar values from the device owner.
The caller names the scanned device for either format. Frequencies use GHz.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from zcu_tools.analysis.fluxdep import project_native_spectrum
from zcu_tools.analysis.fluxdep.native import project_labber_spectrum
from zcu_tools.analysis.spectrum import SpectrumData, format_rawdata
from zcu_tools.datafile import Container, read_spectrum_source
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.dispersive.core import (
    onetone_source_snapshot,
    project_onetone_flux,
)
from zcu_tools.gui.app.dispersive.state import (
    DispersiveState,
    FluxoniumInputs,
    OnetoneEntry,
)
from zcu_tools.resources.predictor_file import load_predictor_file
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams


class LoadService:
    """Read predictor and spectrum files; publish only after validation."""

    def __init__(self, state: DispersiveState) -> None:
        self._state = state

    def load_fit_inputs(self, predictor: str) -> bool:
        """Select a predictor, returning whether its numeric inputs changed.

        Reproject an already-loaded one-tone when inputs change. The selected
        device and recorded units must match the projection contract used on
        Load. Invalid inputs leave the entire pipeline intact.
        """
        if not predictor.strip():
            raise ValueError("Choose a predictor JSON path.")
        path = Path(os.path.expanduser(predictor.strip()))
        loaded = load_predictor_file(path)
        if not isinstance(loaded.params, FluxoniumParams):
            raise ValueError(f"{path} is not a fluxonium predictor.")
        current = self._state.fit_inputs
        if (
            current is not None
            and loaded.params == FluxoniumParams(*current.params)
            and loaded.flux == current.flux
        ):
            self._state.set_predictor_path(str(path))
            return False

        model = loaded.params.build_predictor()
        onetone = self._state.onetone
        if onetone is not None and onetone.device not in loaded.flux.period:
            raise ValueError(
                f"Loaded one-tone device {onetone.device!r} is not in predictor "
                f"{str(path)!r}; available devices: {list(loaded.flux.period)}"
            )
        if onetone is not None:
            raw = onetone.raw.copy()
            raw["fluxs"], zero_devices = project_onetone_flux(
                loaded.flux.to_frame(),
                onetone.device,
                onetone.unit,
                raw["dev_values"],
                onetone.device_snapshot,
            )
            onetone = replace(onetone, raw=raw, zero_devices=zero_devices)
        self._state.set_fit_inputs(
            FluxoniumInputs(model.params, loaded.flux),
            predictor=str(path),
            onetone=onetone,
        )
        return True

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
        names contribute zero and are reported in the entry. The axis and any
        used snapshot scalars must be compatible with predictor units; no units
        are converted.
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
        snapshot = onetone_source_snapshot(source)
        dev_values, freqs, signals2d = format_rawdata(
            projected.dev_values, projected.freqs_mhz * 1e6, projected.signals
        )
        dev_values = dev_values.astype(np.float64)
        fluxs, zero_devices = project_onetone_flux(
            frame, device, unit, dev_values, snapshot
        )
        raw = SpectrumData(
            dev_values=dev_values,
            fluxs=fluxs,
            freqs=freqs.astype(np.float64),
            signals=signals2d.astype(np.complex128),
        )
        self._state.set_onetone(
            OnetoneEntry(
                name=name,
                raw=raw,
                device=device,
                unit=unit,
                device_snapshot=snapshot,
                zero_devices=zero_devices,
            )
        )
        return name
