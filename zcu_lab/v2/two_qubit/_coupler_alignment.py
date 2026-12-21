"""Options and coupler-flux alignment shared by the bias-swept spectroscopy entries."""

from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.fluxdep import find_common_mirror_position
from zcu_tools.analysis.fluxdep.line_state import FluxPickAnalysis
from zcu_tools.cfg_model import FieldMeta

# Rows searched on each side of a guess, as a fraction of the scanned bias range.
_SEARCH_REACH = 0.05


@dataclass(frozen=True)
class SpectroscopyFluxDepOptions:
    """Guess both symmetric biases and choose whether to undo readout errors.

    The guesses are in the DC source unit. Clearing either one only draws the
    maps. readout_correction acts when both qubits have a 3×3 matrix.
    """

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True
    integer_guess: Annotated[
        float | None,
        FieldMeta(
            label="Integer-flux guess",
            unit="DC source unit",
            description="Bias near integer flux; clear it to draw the maps without alignment.",
        ),
        Field(allow_inf_nan=False),
    ] = None
    half_guess: Annotated[
        float | None,
        FieldMeta(
            label="Half-flux guess",
            unit="DC source unit",
            description="Bias near half flux; clear it to draw the maps without alignment.",
        ),
        Field(allow_inf_nan=False),
    ] = None


@dataclass(frozen=True)
class CouplerAlignment:
    """Integer and half biases with their period in the DC source unit, if found.

    lines is None when a guess was cleared or the alignment failed. failure says
    why it failed and is None otherwise.
    """

    lines: FluxPickAnalysis | None
    failure: str | None


def align_coupler_flux(
    dc_values: NDArray[np.float64],
    maps: NDArray[np.float64],
    options: SpectroscopyFluxDepOptions,
) -> CouplerAlignment:
    """Find the integer and half biases about which all four maps are mirrored.

    maps is (4, D, F) return probabilities on the D evenly spaced dc_values;
    unmeasured biases are NaN. Search within 5% of the scanned range on each
    side of each guess, as find_common_mirror_position describes. Nothing is
    searched when a guess is None. Unevenly spaced dc_values raise ValueError.
    """
    if options.integer_guess is None or options.half_guess is None:
        return CouplerAlignment(None, None)
    reach = _SEARCH_REACH * abs(float(dc_values[-1] - dc_values[0]))
    found = []
    for name, guess in (
        ("Integer", options.integer_guess),
        ("Half", options.half_guess),
    ):
        position = find_common_mirror_position(dc_values, list(maps), guess, 2 * reach)
        if position is None:
            return CouplerAlignment(
                None,
                f"no clear mirror symmetry for {name} flux within {guess:.6g} ± {reach:.3g}",
            )
        found.append(position)
    integer, half = found
    if integer == half:
        return CouplerAlignment(None, "both guesses lead to the same bias")
    return CouplerAlignment(
        FluxPickAnalysis(
            flux_half=half, flux_int=integer, flux_period=2 * abs(half - integer)
        ),
        None,
    )
