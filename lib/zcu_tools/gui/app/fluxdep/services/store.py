"""SpectrumStore + SelectionService — collection queries and cross-spectrum
point-cloud selection.

SpectrumStore is a thin query/CRUD facade over State's spectrum collection.
SelectionService assembles the joint point cloud from every spectrum's selected
points and records the cross-spectrum selection mask.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from zcu_tools.gui.app.fluxdep.state import FluxDepState, SpectrumEntry
from zcu_tools.gui.expected_error import FailedPreconditionError

logger = logging.getLogger(__name__)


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

    def set_active(self, name: str | None) -> None:
        self._state.set_active(name)


class SelectionService:
    """Cross-spectrum joint point cloud + selection mask."""

    def __init__(self, state: FluxDepState) -> None:
        self._state = state

    def derive_pointcloud(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Concatenate every spectrum's selected (flux, freq) points.

        A derived value (not stored): the joint cloud the cross-spectrum selector
        operates on. Spectra are concatenated in insertion order; a spectrum with
        no selected points contributes nothing. Raise FailedPreconditionError
        (spectrum_not_aligned) if any spectrum with points lacks alignment.
        """
        if self._state.has_unaligned_points:
            raise FailedPreconditionError(
                "Align all spectra with points before filtering or searching.",
                reason_code="spectrum_not_aligned",
            )
        flux_parts: list[NDArray[np.float64]] = []
        freq_parts: list[NDArray[np.float64]] = []
        for entry in self._state.spectrums.values():
            flux_parts.append(entry.point_fluxs())
            freq_parts.append(np.asarray(entry.points["freqs"], dtype=np.float64))
        if not flux_parts:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        return np.concatenate(flux_parts), np.concatenate(freq_parts)

    def set_selection(
        self,
        selected: NDArray[np.bool_],
        min_distance: float = 0.0,
        brush: NDArray[np.bool_] | None = None,
    ) -> None:
        """Record the cross-spectrum kept mask and brush over the joint cloud.

        Fast-fails if a mask length disagrees with the current joint cloud size
        (a stale mask from before a spectrum was added/removed) or a kept point
        lies outside ``brush``. ``brush`` is the pre-downsample selection that a
        new selector session starts from; None records ``selected`` as the brush.
        ``min_distance`` is the downsample threshold, remembered for that session.
        """
        self._state.set_selection(selected, min_distance, brush)
        logger.debug(
            "set_selection: n_selected=%d/%d", int(selected.sum()), selected.size
        )
