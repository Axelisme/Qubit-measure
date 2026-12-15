from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing_extensions import TypedDict


def format_rawdata(
    dev_values: NDArray[np.float64],
    freqs: NDArray[np.float64],  # in Hz
    signals: NDArray[np.complex128],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
    freqs = freqs / 1e9  # convert to GHz

    if dev_values[0] > dev_values[-1]:  # Ensure that the fluxes are in increasing
        dev_values = dev_values[::-1]
        signals = signals[::-1, :]
    if freqs[0] > freqs[-1]:  # Ensure that the frequencies are in increasing
        freqs = freqs[::-1]
        signals = signals[:, ::-1]

    return dev_values, freqs, signals


def drop_nan_traces(
    dev_values: NDArray[np.float64],
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
    """Return the device axis, frequency axis and complete device traces.

    Signals must have shape (len(dev_values), len(freqs)). Drop a device
    coordinate and its row if any signal in that row has a NaN real or
    imaginary part. Preserve axis units and order, and do not change any
    frequency coordinates. Raise ValueError if the signal shape does not
    match the axes, fewer than two traces remain, or any retained signal
    or axis coordinate is infinite.
    """
    if signals.shape != (dev_values.size, freqs.size):
        raise ValueError(
            "signals shape must match the device and frequency axis lengths"
        )
    keep = ~np.isnan(signals).any(axis=1)
    dev_values = dev_values[keep]
    signals = signals[keep]
    if dev_values.size == 0:
        raise ValueError("No traces remain after dropping traces containing NaN")
    if dev_values.size == 1:
        raise ValueError(
            "At least two traces are required; only one remains after dropping NaN traces"
        )
    if any(np.isinf(values).any() for values in (dev_values, freqs, signals)):
        raise ValueError("The remaining spectrum contains infinite values")
    return dev_values, freqs, signals


class SpectrumData(TypedDict):
    dev_values: NDArray[np.float64]
    fluxs: NDArray[np.float64]
    freqs: NDArray[np.float64]
    signals: NDArray[np.complex128]
