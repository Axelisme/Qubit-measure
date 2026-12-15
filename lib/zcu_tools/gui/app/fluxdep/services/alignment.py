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
        inherited_from: str | None = None,
    ) -> None:
        """Record half/integer flux positions; derive period and re-map fluxs.

        ``flux_period = 2 * |flux_int - flux_half|`` (the device-value span of one
        flux quantum). Re-map the raw spectrum's flux axis in one State commit,
        preserving native points and their completion.
        Pass inherited_from to record a source name; omission records direct alignment.
        Unknown name raises KeyError; nonfinite or coincident positions and
        nonfinite mapped arrays raise ValueError without mutation.
        Must run on the State owner thread.
        """
        entry = self._state.spectrums[name]
        flux_period = 2.0 * abs(flux_int - flux_half)
        alignment = AlignmentPublication(
            flux_half, flux_int, flux_period, inherited_from
        )
        new_fluxs = np.asarray(
            value2flux(entry.raw["dev_values"], flux_half, flux_period),
            dtype=np.float64,
        )
        self._state.set_alignment(name, alignment, new_fluxs)
        logger.debug(
            "set_alignment: %r half=%g int=%g period=%g",
            name,
            flux_half,
            flux_int,
            flux_period,
        )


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

        Sort paired coordinates by device value. State rejects the wrong picker type.

        Complete picking even for zero points. No alignment is required.
        """
        order = np.argsort(dev_values)
        sorted_devs = np.asarray(dev_values, dtype=np.float64)[order]
        sorted_freqs = np.asarray(freqs, dtype=np.float64)[order]
        points = NativePoints(dev_values=sorted_devs, freqs=sorted_freqs)
        self._state.set_points(name, points, page_state)
        logger.debug("set_points: %r n=%d", name, sorted_devs.size)
