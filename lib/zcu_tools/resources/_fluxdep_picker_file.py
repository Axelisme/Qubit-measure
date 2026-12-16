"""Spectrums v3 picker publications, excluding transient brush controls."""

from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.onetone import OneTonePickState
from zcu_tools.analysis.fluxdep.twotone_detect import (
    MergeParams,
    PeakSourceParams,
    SignalProcessingParams,
    Source2Params,
    TwoToneDetectorParams,
)

from . import _fluxdep_hdf5 as hdf


@dataclass(frozen=True, kw_only=True)
class FluxdepTwoTonePick:
    """Published TwoTone detector params and bool mask on the native IQ grid.

    True mask cells retain points. Brush width, mode and history are not saved.
    The parameters use the detector's own units and optional values.
    """

    params: TwoToneDetectorParams
    mask: NDArray[np.bool_]


def write_onetone(group: h5py.Group, state: OneTonePickState) -> None:
    group.attrs["threshold"] = state.threshold
    group.create_dataset(
        "peak_indices", data=np.asarray(state.peak_indices, dtype=np.int64)
    )


def read_onetone(group: h5py.Group) -> OneTonePickState:
    peaks = hdf.read_array(group, "peak_indices", "iu", 1)
    return OneTonePickState(
        threshold=hdf.read_number(group, "threshold"),
        peak_indices=tuple(int(index) for index in peaks),
    )


def _write_peaks(group: h5py.Group, params: PeakSourceParams) -> None:
    hdf.write_numbers(
        group,
        nfa=params.nfa,
        prominence=params.prominence,
        max_fwhm_mhz=params.max_fwhm_mhz,
    )


def _read_peaks(group: h5py.Group) -> PeakSourceParams:
    return PeakSourceParams(
        nfa=hdf.read_number(group, "nfa"),
        prominence=hdf.read_optional_number(group, "prominence"),
        max_fwhm_mhz=hdf.read_number(group, "max_fwhm_mhz"),
    )


def write_twotone(group: h5py.Group, state: FluxdepTwoTonePick) -> None:
    group.create_dataset("mask", data=state.mask)
    params = state.params
    hdf.write_numbers(
        group.create_group("signal"),
        sg_window_mhz=params.signal.sg_window_mhz,
        median_window_mhz=params.signal.median_window_mhz,
    )
    _write_peaks(group.create_group("source1"), params.source1)
    source2 = group.create_group("source2")
    _write_peaks(source2.create_group("peaks"), params.source2.peaks)
    hdf.write_numbers(
        source2,
        min_cell_amplitude=params.source2.min_cell_amplitude,
        max_slope_mhz_per_trace=params.source2.max_slope_mhz_per_trace,
        clip=params.source2.clip,
        smoothing_sigma_mhz=params.source2.smoothing_sigma_mhz,
    )
    merge = group.create_group("merge")
    hdf.write_numbers(merge, min_spacing_mhz=params.merge.min_spacing_mhz)
    merge.attrs["extent_traces"] = hdf.integer(
        params.merge.extent_traces, f"{merge.name}/extent_traces"
    )


def read_twotone(group: h5py.Group) -> FluxdepTwoTonePick:
    signal = hdf.group(group, "signal")
    source2 = hdf.group(group, "source2")
    merge = hdf.group(group, "merge")
    return FluxdepTwoTonePick(
        params=TwoToneDetectorParams(
            signal=SignalProcessingParams(
                sg_window_mhz=hdf.read_optional_number(signal, "sg_window_mhz"),
                median_window_mhz=hdf.read_optional_number(signal, "median_window_mhz"),
            ),
            source1=_read_peaks(hdf.group(group, "source1")),
            source2=Source2Params(
                peaks=_read_peaks(hdf.group(source2, "peaks")),
                min_cell_amplitude=hdf.read_number(source2, "min_cell_amplitude"),
                max_slope_mhz_per_trace=hdf.read_optional_number(
                    source2, "max_slope_mhz_per_trace"
                ),
                clip=hdf.read_number(source2, "clip"),
                smoothing_sigma_mhz=hdf.read_optional_number(
                    source2, "smoothing_sigma_mhz"
                ),
            ),
            merge=MergeParams(
                min_spacing_mhz=hdf.read_number(merge, "min_spacing_mhz"),
                extent_traces=hdf.integer(
                    merge.attrs["extent_traces"], f"{merge.name}/extent_traces"
                ),
            ),
        ),
        mask=hdf.read_array(group, "mask", "b", 2),
    )
