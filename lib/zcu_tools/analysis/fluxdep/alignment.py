"""Mirror alignment of the half and integer flux positions.

Every flux tool uses this judgement: the measurement analyses, the Fluxdep GUI
and the Notebook pickers. A position counts only if the spectrum is clearly
mirrored about it; otherwise the result says why it does not.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.line_state import (
    AlignSignal,
    FluxPickAnalysis,
    FluxPickState,
    evenly_spaced,
    find_common_mirror_position,
    stack_maps,
)
from zcu_tools.utils.process import minus_background

# Searched on each side of a guess, as a fraction of the scanned range.
_SEARCH_REACH = 0.05

# How every flux tool names the choices of its Align on setting.
ALIGN_SIGNAL_LABELS: dict[AlignSignal, str] = {
    "iq": "Complex IQ",
    "magnitude": "Magnitude",
}


@dataclass(frozen=True, slots=True)
class FluxAlignment:
    """Symmetric positions found near two guesses, in device-axis units.

    half and integer are None where no position was accepted. failures explains
    each None in one phrase, the integer line first; it is empty when both lines
    align.
    """

    half: float | None
    integer: float | None
    failures: tuple[str, ...]

    @property
    def lines(self) -> FluxPickAnalysis | None:
        """Both positions with their period, or None unless both lines align."""
        if self.half is None or self.integer is None:
            return None
        return FluxPickAnalysis(
            flux_half=self.half,
            flux_int=self.integer,
            flux_period=2 * abs(self.half - self.integer),
        )

    def apply_to(self, state: FluxPickState) -> tuple[FluxPickState, tuple[str, ...]]:
        """Return state with each aligned line moved, and why any line stayed.

        If the move would put both lines on one bias, state is returned unchanged
        and the reasons say so after failures.
        """
        moved = replace(
            state,
            flux_half=state.flux_half if self.half is None else self.half,
            flux_int=state.flux_int if self.integer is None else self.integer,
        )
        if moved.flux_half == moved.flux_int:
            collision = "aligning would put both lines on the same bias"
            return state, (*self.failures, collision)
        return moved, self.failures


def align_flux(
    dev_values: NDArray[np.float64],
    maps: Sequence[NDArray[np.inexact[Any]]],
    *,
    half_guess: float,
    integer_guess: float,
    text: Callable[[float], str],
) -> FluxAlignment:
    """Find the half and integer positions about which all maps are mirrored.

    Each map is real or complex with one row per dev_values entry; unmeasured
    pixels are NaN. Search within 5% of the scanned range on each side of each
    guess, as find_common_mirror_position describes. text writes a device value
    with its unit for the failure phrases.

    A guess outside the scan, a single or unevenly spaced dev_values, no clear
    symmetry and two guesses that lead to one position are failures in the result,
    not exceptions. Maps that do not match dev_values raise ValueError.
    """
    return _align(dev_values, maps, half_guess, integer_guess, text, advice="")


def align_spectrum(
    signals: NDArray[np.complex128],
    dev_values: NDArray[np.float64],
    guess: FluxPickState,
    *,
    onetone: bool,
    text: Callable[[float], str],
) -> FluxAlignment:
    """Align one complex spectrum near the lines of guess, comparing its align_signal.

    signals is shaped (device, frequency). onetone tells alignment_map how to
    take the magnitude. The search and the failures follow align_flux; a line
    without clear symmetry also names the compared signal and the other choice.
    """
    other: AlignSignal = "magnitude" if guess.align_signal == "iq" else "iq"
    return _align(
        dev_values,
        [alignment_map(signals, guess.align_signal, onetone=onetone)],
        guess.flux_half,
        guess.flux_int,
        text,
        advice=f" comparing {ALIGN_SIGNAL_LABELS[guess.align_signal]}; "
        f"{ALIGN_SIGNAL_LABELS[other]} may align",
    )


def alignment_map(
    signals: NDArray[np.complex128], align_signal: AlignSignal, *, onetone: bool
) -> NDArray[np.inexact[Any]]:
    """Return the values that alignment compares, shaped like signals.

    "iq" is the complex spectrum itself. "magnitude" ignores the phase: the IQ
    magnitude of a OneTone spectrum, or for TwoTone the magnitude left after
    subtracting each device row's median IQ. signals is not modified.
    """
    if align_signal == "iq":
        return signals
    return np.abs(signals if onetone else minus_background(signals, axis=1))


def _align(
    dev_values: NDArray[np.float64],
    maps: Sequence[NDArray[np.inexact[Any]]],
    half_guess: float,
    integer_guess: float,
    text: Callable[[float], str],
    *,
    advice: str,
) -> FluxAlignment:
    """Search both lines; advice ends the phrase of a line without clear symmetry."""
    stack_maps(dev_values, maps)
    if dev_values.size < 2:
        return FluxAlignment(None, None, ("alignment needs more than one bias value",))
    if not evenly_spaced(dev_values):
        return FluxAlignment(None, None, ("alignment needs evenly spaced bias values",))
    low, high = float(dev_values.min()), float(dev_values.max())
    reach = _SEARCH_REACH * (high - low)
    failures: list[str] = []

    def search(name: str, guess: float) -> float | None:
        if not low <= guess <= high:
            failures.append(
                f"the {name}-flux guess {text(guess)} is outside the scan, "
                f"{text(low)} to {text(high)}"
            )
            return None
        position = find_common_mirror_position(dev_values, maps, guess, 2 * reach)
        if position is None:
            failures.append(
                f"no clear mirror symmetry for {name} flux within "
                f"{text(reach)} of {text(guess)}{advice}"
            )
        return position

    integer = search("integer", integer_guess)
    half = search("half", half_guess)
    if half is not None and half == integer:
        return FluxAlignment(None, None, ("both guesses lead to the same bias",))
    return FluxAlignment(half, integer, tuple(failures))
