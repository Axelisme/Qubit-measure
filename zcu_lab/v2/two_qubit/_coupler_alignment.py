"""Options and coupler-flux alignment shared by the bias-swept spectroscopy entries."""

from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.fluxdep import align_flux
from zcu_tools.cfg_model import FieldMeta

from zcu_lab.v2.support.flux_alignment import FluxLines

from ._coupler_bias import BiasDisplay


@dataclass(frozen=True)
class SpectroscopyFluxDepOptions:
    """Guess both symmetric biases and choose whether to undo readout errors.

    The guesses are in the DC source unit. Clearing either one only draws the
    maps. readout_correction uses the saved tables for both qubits, including
    the herald if present, only when all tables are usable.
    """

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True
    integer_guess: Annotated[
        float | None,
        FieldMeta(
            label="Integer-flux guess",
            unit="DC source unit",
            description="Bias near integer flux in the DC source unit, 0.001 for 1 mA on the figure; clear it to draw the maps without alignment.",
        ),
        Field(allow_inf_nan=False),
    ] = None
    half_guess: Annotated[
        float | None,
        FieldMeta(
            label="Half-flux guess",
            unit="DC source unit",
            description="Bias near half flux in the DC source unit, 0.001 for 1 mA on the figure; clear it to draw the maps without alignment.",
        ),
        Field(allow_inf_nan=False),
    ] = None


def align_coupler_flux(
    dc_values: NDArray[np.float64],
    maps: NDArray[np.float64],
    options: SpectroscopyFluxDepOptions,
    display: BiasDisplay,
) -> FluxLines:
    """Find the integer and half biases about which all four maps are mirrored.

    maps is (4, D, F) return probabilities on the D dc_values; unmeasured biases
    are NaN. align_flux describes the search near each guess. Nothing is searched
    when a guess is None. The failure text explains the first bias that does not
    align, with biases as display shows them.
    """
    if options.integer_guess is None or options.half_guess is None:
        return FluxLines(None, None)
    found = align_flux(
        dc_values,
        list(maps),
        half_guess=options.half_guess,
        integer_guess=options.integer_guess,
        text=display.text,
    )
    if found.lines is None:
        return FluxLines(None, found.failures[0])
    return FluxLines(found.lines, None)
