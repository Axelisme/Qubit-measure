"""Mirror alignment of the half and integer lines, shared by every flux tool."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep import (
    FluxAlignment,
    FluxPickState,
    align_flux,
    align_spectrum,
    alignment_map,
)

PERIOD = 6.0
DEVS = np.linspace(-1.0, 5.0, 121)


def _text(value: float) -> str:
    return f"{value:g} mA"


def _spectrum(
    *, drift: float = 0.0, half: float = 0.0, seed: int = 0
) -> NDArray[np.complex128]:
    """A dip mirrored about half and half + PERIOD / 2, with phase drift in rad."""
    freqs = np.linspace(0.0, 1.0, 81)
    line = 0.5 - 0.3 * np.cos(2 * np.pi * (DEVS - half) / PERIOD)
    dip = 0.6 / (1 + ((freqs - line[:, None]) / 0.05) ** 2)
    phase = np.exp(1j * (0.4 + drift * DEVS / np.ptp(DEVS)))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.005, (*dip.shape, 2)) @ np.array([1, 1j])
    return np.asarray((1 - dip) * phase[:, None] + noise, dtype=np.complex128)


def test_align_flux_finds_both_lines_and_their_period() -> None:
    found = align_flux(
        DEVS, [np.abs(_spectrum())], half_guess=0.1, integer_guess=2.9, text=_text
    )

    assert found.failures == ()
    assert found.half == pytest.approx(0.0, abs=0.05)
    assert found.integer == pytest.approx(3.0, abs=0.05)
    assert found.lines is not None
    assert found.lines.flux_period == pytest.approx(PERIOD, abs=0.2)


def test_align_flux_names_each_line_that_does_not_align() -> None:
    found = align_flux(
        DEVS, [np.abs(_spectrum())], half_guess=1.5, integer_guess=7.0, text=_text
    )

    assert (found.half, found.integer, found.lines) == (None, None, None)
    assert found.failures == (
        "the integer-flux guess 7 mA is outside the scan, -1 mA to 5 mA",
        "no clear mirror symmetry for half flux within 0.3 mA of 1.5 mA",
    )


def test_align_flux_rejects_guesses_that_lead_to_the_same_position() -> None:
    found = align_flux(
        DEVS, [np.abs(_spectrum())], half_guess=0.1, integer_guess=-0.1, text=_text
    )

    assert (found.half, found.integer) == (None, None)
    assert found.failures == ("both guesses lead to the same bias",)


def test_align_flux_reports_uneven_bias_steps() -> None:
    devs = DEVS + 0.02 * np.sin(DEVS)

    found = align_flux(
        devs, [np.abs(_spectrum())], half_guess=0.1, integer_guess=2.9, text=_text
    )

    assert (found.half, found.integer) == (None, None)
    assert found.failures == ("alignment needs evenly spaced bias values",)


@pytest.mark.parametrize("guesses", [(0.1, 2.9), (8.0, 9.0)], ids=["inside", "outside"])
def test_align_flux_rejects_maps_that_do_not_match_the_bias_axis(
    guesses: tuple[float, float],
) -> None:
    half, integer = guesses

    with pytest.raises(ValueError, match="one row per device value"):
        align_flux(
            DEVS, [np.zeros((5, 4))], half_guess=half, integer_guess=integer, text=_text
        )


def test_align_flux_reports_a_scan_with_one_bias() -> None:
    found = align_flux(
        np.array([1.0]),
        [np.ones((1, 4))],
        half_guess=1.0,
        integer_guess=2.0,
        text=_text,
    )

    assert found.failures == ("alignment needs more than one bias value",)


def test_applying_an_alignment_keeps_both_lines_that_would_meet() -> None:
    state = FluxPickState(flux_half=0.1, flux_int=-0.3)
    found = FluxAlignment(half=-0.3, integer=None, failures=("integer stayed",))

    kept, reasons = found.apply_to(state)

    assert kept == state
    assert reasons == (
        "integer stayed",
        "aligning would put both lines on the same bias",
    )


def test_applying_an_alignment_moves_only_the_line_that_aligned() -> None:
    state = FluxPickState(flux_half=0.1, flux_int=1.5, align_signal="magnitude")
    found = align_spectrum(_spectrum(), DEVS, state, onetone=True, text=_text)

    moved, reasons = found.apply_to(state)

    assert found.integer is None
    assert reasons == found.failures
    assert moved.flux_half == pytest.approx(0.0, abs=0.05)
    assert moved.flux_half == found.half
    assert (moved.flux_int, moved.align_signal) == (1.5, "magnitude")


@pytest.mark.parametrize("onetone", [False, True])
def test_magnitude_aligns_a_spectrum_whose_phase_drifts(onetone: bool) -> None:
    signals = _spectrum(drift=6.0)
    guess = FluxPickState(flux_half=0.1, flux_int=2.9)

    iq = align_spectrum(signals, DEVS, guess, onetone=onetone, text=_text)
    magnitude = align_spectrum(
        signals,
        DEVS,
        replace(guess, align_signal="magnitude"),
        onetone=onetone,
        text=_text,
    )

    assert iq.lines is None
    assert iq.failures[0] == (
        "no clear mirror symmetry for integer flux within 0.3 mA of 2.9 mA "
        "comparing Complex IQ; Magnitude may align"
    )
    assert magnitude.half == pytest.approx(0.0, abs=0.05)
    assert magnitude.integer == pytest.approx(3.0, abs=0.05)


def test_alignment_map_keeps_iq_and_removes_a_twotone_background() -> None:
    background = np.array([[1 + 1j], [-2 + 0.5j]])
    contrast = np.array([[0, 0, 3 + 4j], [0, 1j, 0]])
    signals = np.asarray(background + contrast, dtype=np.complex128)

    np.testing.assert_array_equal(alignment_map(signals, "iq", onetone=False), signals)
    np.testing.assert_allclose(
        alignment_map(signals, "magnitude", onetone=True), np.abs(signals)
    )
    np.testing.assert_allclose(
        alignment_map(signals, "magnitude", onetone=False), np.abs(contrast)
    )
