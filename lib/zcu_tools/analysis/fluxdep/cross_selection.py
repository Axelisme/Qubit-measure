"""Multi-spectrum region editing and point selection in calibrated flux/GHz."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._cross_selection_inputs import (
    CrossSelectionBackground as CrossSelectionBackground,
)
from ._cross_selection_inputs import (
    CrossSelectionInputs as CrossSelectionInputs,
)
from ._cross_selection_inputs import (
    CrossSelectionSpectrum as CrossSelectionSpectrum,
)
from .stroke import BrushStroke, apply_grid_stroke


@dataclass(frozen=True, slots=True)
class CrossSelectionState:
    """Region masks on the raw device × GHz grids, indexed by spectrum name.

    Missing names are all selected. Spectra currently without points may
    retain a stored mask.
    """

    regions: Mapping[str, NDArray[np.bool_]]


@dataclass(frozen=True, slots=True)
class CrossSelectionResult:
    """Detached calibrated coordinates and kept masks in spectrum/point order.

    fluxs/freqs are the concatenated *full* cloud, including coincident points.
    selected has one boolean point mask for each input spectrum.
    All-false or empty results are valid.
    """

    fluxs: NDArray[np.float64]
    freqs: NDArray[np.float64]
    selected: tuple[NDArray[np.bool_], ...]

    @property
    def point_mask(self) -> NDArray[np.bool_]:
        """Return the masks concatenated in full-cloud order for display."""
        return (
            np.concatenate(self.selected)
            if self.selected
            else np.empty(0, dtype=np.bool_)
        )


def make_cross_selection_state(
    inputs: CrossSelectionInputs,
    *,
    regions: Mapping[str, NDArray[np.bool_]] | None = None,
) -> CrossSelectionState:
    """Detach supplied masks, defaulting missing names to all selected.

    Raise ValueError for masks that do not match their current raw grids.
    """
    supplied = {} if regions is None else regions
    _validate_regions(inputs, supplied)
    return CrossSelectionState(_copy_regions(supplied))


def stroke_cross_selection_state(
    inputs: CrossSelectionInputs,
    state: CrossSelectionState,
    stroke: BrushStroke,
    names: Sequence[str],
) -> CrossSelectionState:
    """Paint only named spectra at their calibrated flux/GHz cell centers.

    Return new masks in native grid order, even with a negative period.
    Raise ValueError for unknown names, invalid masks or invalid geometry.
    Do not mutate the supplied state.
    """
    targets = _named_spectra(inputs, names)
    _validate_regions(inputs, state.regions)
    regions = _copy_regions(state.regions)
    for spectrum in targets:
        region = regions.get(spectrum.name)
        if region is None:
            region = np.ones(
                (spectrum.dev_values.size, spectrum.freqs.size), dtype=np.bool_
            )
        apply_grid_stroke(spectrum.grid_fluxs(), spectrum.freqs, region, stroke)
        regions[spectrum.name] = region
    return CrossSelectionState(regions)


def fill_cross_selection_state(
    inputs: CrossSelectionInputs,
    state: CrossSelectionState,
    names: Sequence[str],
    *,
    select: bool,
) -> CrossSelectionState:
    """Select or erase every cell of just the named spectra without mutation.

    Unknown names, invalid masks or non-boolean select raise ValueError.
    """
    targets = _named_spectra(inputs, names)
    _validate_regions(inputs, state.regions)
    _validate_boolean(select)
    regions = _copy_regions(state.regions)
    for spectrum in targets:
        regions[spectrum.name] = np.full(
            (spectrum.dev_values.size, spectrum.freqs.size), select, dtype=np.bool_
        )
    return CrossSelectionState(regions)


def select_points(
    inputs: CrossSelectionInputs,
    regions: Mapping[str, NDArray[np.bool_]],
) -> tuple[NDArray[np.bool_], ...]:
    """Return kept-point masks in inputs.spectrums order, without mutation.

    Find the nearest cell center independently in native device and GHz units.
    Ties choose the lower coordinate. Missing names use all cells; names not in
    inputs have no effect. Invalid masks raise ValueError.
    """
    _validate_regions(inputs, regions)
    return tuple(
        _points_in_region(spectrum, regions.get(spectrum.name))
        for spectrum in inputs.spectrums
    )


def analyze_cross_selection(
    inputs: CrossSelectionInputs, state: CrossSelectionState
) -> CrossSelectionResult:
    """Project the current cloud with region lookup.

    Return detached coordinates and masks. Invalid masks raise ValueError.
    """
    return CrossSelectionResult(
        _join_vectors(tuple(s.point_fluxs() for s in inputs.spectrums)),
        _join_vectors(tuple(s.points["freqs"] for s in inputs.spectrums)),
        select_points(inputs, state.regions),
    )


def validate_region_mask(mask: NDArray[np.bool_], shape: tuple[int, ...]) -> None:
    """Check for an unmasked bool array with the supplied raw grid shape.

    Raise ValueError before any mutation if dtype or shape does not match.
    """
    if mask.dtype != np.bool_ or mask.shape != shape or np.ma.isMaskedArray(mask):
        raise ValueError(f"region mask must be a bool array of grid shape {shape}")


def _points_in_region(
    spectrum: CrossSelectionSpectrum, region: NDArray[np.bool_] | None
) -> NDArray[np.bool_]:
    if region is None:
        return np.ones(spectrum.points["freqs"].size, dtype=np.bool_)
    x = _nearest_cells(spectrum.dev_values, spectrum.points["dev_values"])
    y = _nearest_cells(spectrum.freqs, spectrum.points["freqs"])
    return region[x, y]


def _nearest_cells(
    axis: NDArray[np.float64], points: NDArray[np.float64]
) -> NDArray[np.intp]:
    descending = axis[0] > axis[-1]
    ascending = axis[::-1] if descending else axis
    right = np.searchsorted(ascending, points).clip(1, axis.size - 1)
    left = right - 1
    nearest = np.where(
        points - ascending[left] <= ascending[right] - points, left, right
    )
    return axis.size - 1 - nearest if descending else nearest


def _join_vectors(parts: tuple[NDArray[np.float64], ...]) -> NDArray[np.float64]:
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)


def _validate_boolean(value: object) -> None:
    if not isinstance(value, bool):
        raise ValueError("select must be bool")


def _named_spectra(
    inputs: CrossSelectionInputs, names: Sequence[str]
) -> tuple[CrossSelectionSpectrum, ...]:
    requested = set(names)
    unknown = requested.difference(s.name for s in inputs.spectrums)
    if unknown:
        raise ValueError(f"unknown spectrum names: {', '.join(sorted(unknown))}")
    return tuple(s for s in inputs.spectrums if s.name in requested)


def _validate_regions(
    inputs: CrossSelectionInputs, regions: Mapping[str, NDArray[np.bool_]]
) -> None:
    for spectrum in inputs.spectrums:
        if spectrum.name in regions:
            validate_region_mask(
                regions[spectrum.name], (spectrum.dev_values.size, spectrum.freqs.size)
            )


def _copy_regions(
    regions: Mapping[str, NDArray[np.bool_]],
) -> dict[str, NDArray[np.bool_]]:
    return {name: mask.copy() for name, mask in regions.items()}
