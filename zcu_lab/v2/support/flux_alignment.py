"""Options and symmetric biases shared by the flux-map analyses.

Each experiment draws its own map. Everything here is free of GUI and figures.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.fluxdep import (
    ALIGN_SIGNAL_LABELS,
    AlignSignal,
    FluxPickState,
    align_spectrum,
)
from zcu_tools.analysis.fluxdep.line_state import FluxPickAnalysis
from zcu_tools.cfg_model import FieldMeta


@dataclass(frozen=True)
class FluxAlignOptions:
    """Where to look for both symmetric biases, in the flux device's unit.

    Clearing either guess only draws the map. auto_align=False uses the guesses
    as they are. align_signal is what the alignment compares; the figure is the
    same for both.
    """

    integer_guess: Annotated[
        float | None,
        FieldMeta(
            label="Integer-flux guess",
            unit="flux device unit",
            description="Bias near integer flux in the flux device's unit; clear it to draw only the map.",
        ),
        Field(allow_inf_nan=False),
    ] = None
    half_guess: Annotated[
        float | None,
        FieldMeta(
            label="Half-flux guess",
            unit="flux device unit",
            description="Bias near half flux in the flux device's unit; clear it to draw only the map.",
        ),
        Field(allow_inf_nan=False),
    ] = None
    auto_align: Annotated[
        bool,
        FieldMeta(
            label="Auto align",
            description="Move each guess to the symmetric bias nearby; turn it off to use the guesses as they are.",
        ),
    ] = True
    align_signal: Annotated[
        AlignSignal,
        FieldMeta(
            label="Align on",
            description="Choose what Auto align compares; choose Magnitude if the readout phase drifts during the scan.",
            choice_labels=tuple(ALIGN_SIGNAL_LABELS.values()),
        ),
    ] = "iq"


@dataclass(frozen=True)
class FluxLines:
    """Integer and half biases with their period, in the flux device's unit.

    lines is None when a guess was cleared or a bias was not found. failure says
    why it was not found, one bias per line, and is None otherwise.
    """

    lines: FluxPickAnalysis | None
    failure: str | None


def choose_flux_lines(
    signals: NDArray[np.complex128],
    dev_values: NDArray[np.float64],
    options: FluxAlignOptions,
    *,
    onetone: bool,
    text: Callable[[float], str],
) -> FluxLines:
    """Align one complex map as options ask, or take the guesses as they are.

    signals is shaped (bias, frequency) with one row per dev_values entry;
    unmeasured rows are NaN. onetone marks a resonator map, which decides how the
    magnitude is taken. text writes a bias with its unit for the failure text.

    Both biases must align to give lines. Unevenly spaced biases, a guess outside
    the scan and equal positions are failures in the result, not exceptions.
    """
    half, integer = options.half_guess, options.integer_guess
    if half is None or integer is None:
        return FluxLines(None, None)
    if options.auto_align:
        guess = FluxPickState(
            flux_half=half, flux_int=integer, align_signal=options.align_signal
        )
        found = align_spectrum(signals, dev_values, guess, onetone=onetone, text=text)
        return FluxLines(found.lines, "\n".join(found.failures) or None)
    if half == integer:
        return FluxLines(None, "integer and half flux are at the same bias")
    return FluxLines(FluxPickAnalysis(half, integer, 2 * abs(integer - half)), None)
