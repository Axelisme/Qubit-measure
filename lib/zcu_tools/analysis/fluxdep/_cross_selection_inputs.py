"""Detached grid, calibration and plot inputs for cross-spectrum selection."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from .models import NativePoints


@dataclass(frozen=True, slots=True)
class CrossSelectionBackground:
    """Read-only display background for one nonempty spectrum.

    name is its nonempty collection name. fluxs/freqs are finite float64 1-D
    calibrated-flux/GHz axes, strictly monotone with at least two samples.
    real_signals is a flux-major float64 matrix; masked/NaN samples represent
    missing data, infinity is invalid. Construction copies all arrays and raises
    ValueError on invalid data. Numerical preprocessing belongs to analysis.
    """

    name: str
    fluxs: NDArray[np.float64]
    freqs: NDArray[np.float64]
    real_signals: NDArray[np.float64]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("background name must be nonempty")
        fluxs = _capture_axis(self.fluxs, "flux axis")
        freqs = _capture_axis(self.freqs, "frequency axis")
        if self.real_signals.dtype != np.float64 or self.real_signals.shape != (
            fluxs.size,
            freqs.size,
        ):
            raise ValueError("real_signals must be a flux-major float64 matrix")
        signals = np.array(np.ma.filled(self.real_signals, np.nan), copy=True)
        if np.isinf(signals).any():
            raise ValueError("real_signals must not contain infinity")
        signals.setflags(write=False)
        object.__setattr__(self, "fluxs", fluxs)
        object.__setattr__(self, "freqs", freqs)
        object.__setattr__(self, "real_signals", signals)


@dataclass(frozen=True, slots=True)
class CrossSelectionSpectrum:
    """One named spectrum's raw grid, current affine mapping and native points.

    dev_values and freqs are strictly monotone device and GHz axes. points is
    nonempty and has paired native device and GHz arrays in point order. The
    calibrated axis is offset + dev_values / period, with signed nonzero period
    in native units per flux quantum. Construction copies the arrays read-only
    and raises ValueError for invalid data.
    """

    name: str
    dev_values: NDArray[np.float64]
    freqs: NDArray[np.float64]
    offset: float
    period: float
    points: NativePoints

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("spectrum name must be nonempty")
        validate_finite_number(self.offset, "offset")
        validate_finite_number(self.period, "period")
        if self.period == 0:
            raise ValueError("period must be nonzero")
        devs = _capture_vector(self.points["dev_values"], "point device values")
        freqs = _capture_vector(self.points["freqs"], "point frequencies")
        if devs.shape != freqs.shape:
            raise ValueError(
                "point device values and frequencies must have the same length"
            )
        object.__setattr__(
            self, "dev_values", _capture_axis(self.dev_values, "device axis")
        )
        object.__setattr__(self, "freqs", _capture_axis(self.freqs, "frequency axis"))
        object.__setattr__(self, "points", NativePoints(dev_values=devs, freqs=freqs))

    def grid_fluxs(self) -> NDArray[np.float64]:
        """Return the raw device axis in calibrated flux, retaining grid order."""
        return self.offset + self.dev_values / self.period

    def point_fluxs(self) -> NDArray[np.float64]:
        """Return the annotated device positions in calibrated flux, retaining point order."""
        return self.offset + self.points["dev_values"] / self.period


@dataclass(frozen=True, slots=True)
class CrossSelectionInputs:
    """Current spectra in collection order, optional backgrounds and joint bounds.

    spectrums have distinct names and contain points; it may be empty. Pass an
    empty backgrounds tuple when no rendering is needed. flux_bound/freq_bound
    are finite (lower, upper) intervals, with positive spans enclosing grids,
    points and backgrounds. Invalid names, coordinates or bounds raise ValueError.
    """

    spectrums: tuple[CrossSelectionSpectrum, ...]
    backgrounds: tuple[CrossSelectionBackground, ...]
    flux_bound: tuple[float, float]
    freq_bound: tuple[float, float]

    def __post_init__(self) -> None:
        if len({s.name for s in self.spectrums}) != len(self.spectrums):
            raise ValueError("spectrum names must be unique")
        _validate_bound(self.flux_bound, "flux_bound")
        _validate_bound(self.freq_bound, "freq_bound")
        for spectrum in self.spectrums:
            _enclose(
                self.flux_bound,
                "flux_bound",
                spectrum.grid_fluxs(),
                spectrum.point_fluxs(),
            )
            _enclose(
                self.freq_bound, "freq_bound", spectrum.freqs, spectrum.points["freqs"]
            )
        for background in self.backgrounds:
            _enclose(self.flux_bound, "flux_bound", background.fluxs)
            _enclose(self.freq_bound, "freq_bound", background.freqs)


def _enclose(
    bound: tuple[float, float], name: str, *vectors: NDArray[np.float64]
) -> None:
    for vector in vectors:
        if (
            not np.isfinite(vector).all()
            or vector.min() < bound[0]
            or vector.max() > bound[1]
        ):
            raise ValueError(f"{name} must enclose the finite spectrum and points")


def _capture_vector(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    if (
        np.ma.isMaskedArray(values)
        or values.dtype != np.float64
        or values.ndim != 1
        or values.size == 0
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{name} must be a nonempty finite float64 vector")
    captured = values.copy()
    captured.setflags(write=False)
    return captured


def _capture_axis(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    axis = _capture_vector(values, name)
    differences = np.diff(axis)
    if axis.size < 2 or not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError(f"{name} must be strictly monotone with at least two samples")
    return axis


def _validate_bound(bound: tuple[float, float], name: str) -> None:
    if len(bound) != 2:
        raise ValueError(f"{name} must be a finite (lower, upper) tuple")
    for value in bound:
        validate_finite_number(value, name)
    span = bound[1] - bound[0]
    if not np.isfinite(span) or span <= 0:
        raise ValueError(f"{name} must have a finite positive span")


def validate_finite_number(value: object, name: str) -> None:
    """Reject nonnumeric, boolean or nonfinite inputs with a field-specific error."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        finite = isfinite(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not finite:
        raise ValueError(f"{name} must be a finite number")
