"""Qt-free types shared by Measure and its external callers."""

from __future__ import annotations

from dataclasses import dataclass


# ADR-0072 keeps this module free of Qt and GUI state for external callers.
@dataclass
class FluxPickResult:
    """Accepted device-axis line positions and period for measure analysis.

    flx_half is the half-flux position, flx_int the integer-flux position, and
    flx_period is twice their absolute distance, all in input device-axis units.
    No context is retained."""

    flx_half: float
    flx_int: float
    flx_period: float
