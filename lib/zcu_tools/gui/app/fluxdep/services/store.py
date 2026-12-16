"""Collection commands and current cross-spectrum region projection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionBackground,
    CrossSelectionInputs,
    CrossSelectionSpectrum,
    select_points,
)
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.processing import cast2real_and_norm
from zcu_tools.gui.app.fluxdep.state import FluxDepState, SpectrumEntry
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError


class SpectrumStore:
    """Query / CRUD facade over the spectrum collection."""

    def __init__(self, state: FluxDepState) -> None:
        self._state = state

    def list_spectrums(self) -> list[str]:
        return list(self._state.spectrums.keys())

    def get_spectrum(self, name: str) -> SpectrumEntry:
        """Return State's live entry by literal name on the owner thread.

        Unknown names raise InvalidInputError (unknown_spectrum); foreign
        threads raise RuntimeError. The entry is not copied.
        """
        return self._state.get_spectrum(name)

    def remove_spectrum(self, name: str) -> None:
        self._state.remove_spectrum(name)

    def set_device(self, name: str, device: str) -> bool:
        """Set a trimmed device label on the owner without advancing versions.

        Return whether it changed. Unknown spectrum or blank device raises
        InvalidInputError without changing the collection.
        """
        entry = self._state.get_spectrum(name)
        device = device.strip()
        if not device:
            raise InvalidInputError("Device name cannot be blank")
        if entry.device == device:
            return False
        self._state.spectrums[name] = replace(entry, device=device)
        return True

    def move_spectrum(self, name: str, index: int) -> bool:
        """Move a spectrum to a zero-based position on the owner.

        Return whether the order changed. Unknown names or out-of-range indices
        raise InvalidInputError. Membership and its version do not change.
        """
        self._state.get_spectrum(name)
        entries = self._state.spectrums
        names = list(entries)
        if not 0 <= index < len(names):
            raise InvalidInputError(f"Spectrum position {index} is out of range")
        if names[index] == name:
            return False
        names.remove(name)
        names.insert(index, name)
        self._state.spectrums = {key: entries[key] for key in names}
        return True

    def set_active(self, name: str | None) -> None:
        self._state.set_active(name)


class SelectionService:
    """Read the current grids and point selection; publish replacement regions."""

    def __init__(self, state: FluxDepState) -> None:
        self._state = state

    def derive_pointcloud(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Concatenate every spectrum's selected (flux, freq) points.

        A derived value (not stored): the joint cloud the cross-spectrum selector
        operates on. Spectra are concatenated in insertion order; a spectrum with
        no selected points contributes nothing. Raise FailedPreconditionError
        (spectrum_not_aligned) if any spectrum with points lacks alignment.
        """
        self._require_aligned_points()
        flux_parts: list[NDArray[np.float64]] = []
        freq_parts: list[NDArray[np.float64]] = []
        for entry in self._state.spectrums.values():
            flux_parts.append(entry.point_fluxs())
            freq_parts.append(np.asarray(entry.points["freqs"], dtype=np.float64))
        if not flux_parts:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        return np.concatenate(flux_parts), np.concatenate(freq_parts)

    def cross_selection_inputs(self) -> CrossSelectionInputs:
        """Read detached grids and points for all nonempty spectra on the owner.

        Joint bounds enclose the calibrated grids and the cloud. No backgrounds
        are prepared here. An empty collection returns empty inputs; any points
        without alignment raise FailedPreconditionError (spectrum_not_aligned).
        """
        self._require_aligned_points()
        if (issue := self._state.filter_grid_issue) is not None:
            raise FailedPreconditionError(issue, reason_code="unusable_spectrum")
        spectrums = tuple(
            CrossSelectionSpectrum(
                name=entry.name,
                dev_values=entry.raw["dev_values"],
                freqs=entry.raw["freqs"],
                offset=entry.flux_offset,
                period=entry.flux_period,
                points=NativePoints(
                    dev_values=np.asarray(entry.points["dev_values"], dtype=np.float64),
                    freqs=np.asarray(entry.points["freqs"], dtype=np.float64),
                ),
            )
            for entry in self._state.spectrums.values()
            if entry.point_count
        )
        return CrossSelectionInputs(
            spectrums,
            (),
            _joint_bounds(
                tuple(v for s in spectrums for v in (s.grid_fluxs(), s.point_fluxs()))
            ),
            _joint_bounds(
                tuple(v for s in spectrums for v in (s.freqs, s.points["freqs"]))
            ),
        )

    def published_regions(self) -> dict[str, NDArray[np.bool_]]:
        """Read published raw-grid masks by name on the owner, omitting unpublished ones.

        The masks are State-owned; callers that edit must first make a copy.
        """
        self._state.assert_owner_thread()
        return {
            name: entry.region_mask
            for name, entry in self._state.spectrums.items()
            if entry.region_mask is not None
        }

    def kept_points(self) -> dict[str, NDArray[np.bool_]]:
        """Compute published kept-point masks for nonempty spectra in collection order.

        The detached masks use the current regions, alignment and min distance.
        Raise FailedPreconditionError (spectrum_not_aligned) for unaligned points.
        """
        inputs = self.cross_selection_inputs()
        kept = select_points(
            inputs, self.published_regions(), self._state.selection.min_distance
        )
        return {s.name: mask for s, mask in zip(inputs.spectrums, kept, strict=True)}

    def set_selection(
        self, regions: Mapping[str, NDArray[np.bool_]], min_distance: float
    ) -> None:
        """Publish detached raw-grid masks and a finite nonnegative threshold.

        Only supplied spectrum names change. Unknown names or invalid masks
        and distance fail before publication. Must run on the State owner.
        """
        self._state.set_selection(regions, min_distance)

    def _require_aligned_points(self) -> None:
        self._state.assert_owner_thread()
        if self._state.has_unaligned_points:
            raise FailedPreconditionError(
                "Align all spectra with points before filtering or searching.",
                reason_code="spectrum_not_aligned",
            )


@dataclass(frozen=True, slots=True)
class _SelectionBackground:
    raw_fluxs: NDArray[np.float64]
    raw_signals: NDArray[np.complex128]
    plot: CrossSelectionBackground


class SelectionBackgrounds:
    """Project and cache Filter backgrounds by spectrum and raw-array identity."""

    def __init__(self) -> None:
        """Start with no cached backgrounds; the caller owns invalidation."""
        self._cache: dict[str, _SelectionBackground] = {}

    def discard(self, name: str) -> None:
        """Release the background for a removed spectrum; absence is harmless."""
        self._cache.pop(name, None)

    def clear(self) -> None:
        """Release every background and raw-array reference after work replacement."""
        self._cache.clear()

    def read(
        self, entry: SpectrumEntry, spectrum: CrossSelectionSpectrum
    ) -> CrossSelectionBackground:
        """Return a background in the matching spectrum's calibrated flux and GHz.

        Reuse it until raw axes or signals change. Blank incomplete opened
        traces; numerical and invalid-coordinate errors propagate from analysis.
        """
        fluxs, signals = entry.raw["fluxs"], entry.raw["signals"]
        cached = self._cache.get(entry.name)
        if (
            cached is not None
            and cached.raw_fluxs is fluxs
            and cached.raw_signals is signals
        ):
            return cached.plot
        grid = entry.session_grid
        use_phase = entry.spec_type == "TwoTone"
        if grid is not None and not grid.complete.all():
            values = np.full(signals.shape, np.nan, dtype=np.float64)
            if grid.complete.any():
                values[grid.complete] = cast2real_and_norm(
                    signals[grid.complete], use_phase=use_phase
                )
        else:
            values = cast2real_and_norm(signals, use_phase=use_phase)
        plot = CrossSelectionBackground(
            entry.name, spectrum.grid_fluxs(), spectrum.freqs, values
        )
        self._cache[entry.name] = _SelectionBackground(fluxs, signals, plot)
        return plot


def _joint_bounds(vectors: tuple[NDArray[np.float64], ...]) -> tuple[float, float]:
    if not vectors:
        return (0.0, 1.0)
    return min(float(v.min()) for v in vectors), max(float(v.max()) for v in vectors)
