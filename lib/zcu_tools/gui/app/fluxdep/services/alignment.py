"""AlignmentService + PointsService — record line-picking / point-selection
results into State, deriving the flux coordinate from the device-value axis.

Both are thin: the interactive picking happens in the UI widgets; these services
take the resulting scalars/arrays, compute the flux mapping (``value2flux``), and
write the spectrum entry on the Qt main thread.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.onetone import OneTonePickState
from zcu_tools.analysis.fluxdep.twotone import TwoTonePickState
from zcu_tools.gui.app.fluxdep.state import (
    AlignmentPublication,
    FluxDepState,
)
from zcu_tools.simulate import value2flux

logger = logging.getLogger(__name__)


class AlignmentService:
    """Writes a spectrum's flux alignment (from the line-picker)."""

    def __init__(self, state: FluxDepState) -> None:
        self._state = state

    def set_alignment(
        self,
        name: str,
        flux_half: float,
        flux_int: float,
    ) -> None:
        """Publish native half/integer lines with no source; update any followers.

        Derive a positive period of twice the line spacing, except when
        detaching without moving either line, which preserves the signed period. Unknown name raises
        KeyError; nonfinite/coincident lines or a nonfinite mapped axis raise
        ValueError without mutation. Call on the State owner thread.
        """
        entry = self._state.spectrums[name]
        if entry.alignment_source is not None and (flux_half, flux_int) == (
            entry.flux_half,
            entry.flux_int,
        ):
            period = entry.flux_period
        else:
            period = 2.0 * abs(flux_int - flux_half)
        self._publish(name, AlignmentPublication(flux_half, flux_int, period))

    def link_alignment(self, name: str, source: str) -> None:
        """Copy an eligible source's native lines and signed period unchanged.

        Remap each affected spectrum on its own device axis, without checking
        the device, unit, or line spacing. Existing followers switch to source.
        InvalidInputError rejects an ineligible source; KeyError rejects an
        unknown target; ValueError rejects nonfinite or coincident lines or a
        nonfinite mapped axis. Call on the State owner thread.
        """
        entry = self._state.require_alignment_source(name, source)
        self._publish(
            name,
            AlignmentPublication(
                entry.flux_half, entry.flux_int, entry.flux_period, source
            ),
        )

    def _publish(self, name: str, alignment: AlignmentPublication) -> None:
        entry = self._state.spectrums[name]
        new_fluxs = value2flux(
            entry.raw["dev_values"], alignment.flux_half, alignment.flux_period
        )
        self._state.set_alignment(name, alignment, new_fluxs)
        logger.debug("publish alignment: %r %s", name, alignment)


class PointsService:
    """Writes a spectrum's selected points (from the point-selection widget)."""

    def __init__(self, state: FluxDepState) -> None:
        self._state = state

    def set_points(
        self,
        name: str,
        dev_values: NDArray[np.float64],
        freqs: NDArray[np.float64],
        page_state: OneTonePickState | TwoTonePickState,
    ) -> None:
        """Record selected (dev_value, freq) points and the picker snapshot.

        Sort paired coordinates by device value. Raise ValueError if the
        coordinate arrays have different lengths or the picker type is wrong.

        Complete picking even for zero points. No alignment is required.
        """
        if len(dev_values) != len(freqs):
            raise ValueError(
                "Device and frequency coordinates must have the same length"
            )
        order = np.argsort(dev_values)
        sorted_devs = np.asarray(dev_values, dtype=np.float64)[order]
        sorted_freqs = np.asarray(freqs, dtype=np.float64)[order]
        points = NativePoints(dev_values=sorted_devs, freqs=sorted_freqs)
        self._state.set_points(name, points, page_state)
        logger.debug("set_points: %r n=%d", name, sorted_devs.size)
