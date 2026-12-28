"""Analysis options and dip fits shared by the conditional spectroscopy entries."""

from dataclasses import dataclass
from itertools import product
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.fitting.spectrum import (
    NoPeakCandidate,
    SpectrumFit,
    SpectrumFitOptions,
    fit_spectrum,
)
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment.v2.utils.populations import (
    can_correct_readout,
    estimate_population,
)

from ._readout import HeraldedPairStats, PairStats


@dataclass(frozen=True)
class SpectroscopyOptions:
    """Choose one dip for each prepared state and whether to undo readout errors.

    States name Qubit1 then Qubit2. An expected center in MHz selects the
    deepest dip within two scan steps or half that dip's width of it,
    whichever is larger. None selects the most prominent dip. min_snr gates
    both the prominence and the depth below the median, in noise units.
    readout_correction uses the saved tables for both qubits, including
    the herald if present, only when all tables are usable.
    """

    readout_correction: Annotated[bool, FieldMeta(label="Readout correction")] = True
    expected_center_gg: Annotated[
        float | None,
        FieldMeta(
            label="Expected center · gg",
            unit="MHz",
            description="Take the deepest dip near this frequency; blank takes the most prominent dip.",
        ),
        Field(allow_inf_nan=False),
    ] = None
    expected_center_ge: Annotated[
        float | None,
        FieldMeta(
            label="Expected center · ge",
            unit="MHz",
            description="Take the deepest dip near this frequency; blank takes the most prominent dip.",
        ),
        Field(allow_inf_nan=False),
    ] = None
    expected_center_eg: Annotated[
        float | None,
        FieldMeta(
            label="Expected center · eg",
            unit="MHz",
            description="Take the deepest dip near this frequency; blank takes the most prominent dip.",
        ),
        Field(allow_inf_nan=False),
    ] = None
    expected_center_ee: Annotated[
        float | None,
        FieldMeta(
            label="Expected center · ee",
            unit="MHz",
            description="Take the deepest dip near this frequency; blank takes the most prominent dip.",
        ),
        Field(allow_inf_nan=False),
    ] = None
    min_snr: Annotated[
        float,
        FieldMeta(
            label="Min SNR",
            unit="a.u.",
            description="Minimum dip prominence and depth below the median / noise sigma.",
        ),
        Field(ge=0, allow_inf_nan=False),
    ] = 5.0


@dataclass(frozen=True)
class DipFit:
    """The fitted dip of one prepared state, or why there is none.

    The center and FWHM are in MHz with their fit standard errors. Without a
    fit, reason says why and the other fields are None.
    """

    center_mhz: float | None = None
    error_mhz: float | None = None
    fwhm_mhz: float | None = None
    fwhm_error_mhz: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class SpectroscopyAnalysis:
    """The fitted dip of each prepared state; states name Qubit1 then Qubit2."""

    gg: DipFit
    ge: DipFit
    eg: DipFit
    ee: DipFit


def heralded_return_spectra(
    s: HeraldedPairStats, *, correct: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return probabilities and shot SEM in gg/ge/eg/ee order, then scan axes.

    Both final X pulses invert the prepared state. Only g/e heralds count;
    include all terminal classes in the total. Use usable saved calibrations
    unless correct is False. Missing groups give NaN.
    """
    start = [(s.h1, s.q1), (s.h2, s.q2)]
    corrected = correct and can_correct_readout(s)
    values, errors = [], []
    flipped = product((s.q1.e, s.q1.g), (s.q2.e, s.q2.g))
    for state, (q1, q2) in enumerate(flipped):
        # Only the first estimate warns about a failed correction of the full scan.
        fractions, sem = estimate_population(
            q1, q2, start=start, correct=correct if state == 0 else corrected
        )
        values.append(fractions[..., state])
        errors.append(sem[..., state])
    return np.stack(values), np.stack(errors)


def return_spectra(
    stats: PairStats, *, correct: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the joint return probability and shot SEM of gg, ge, eg and ee.

    The scan axes are prepared Qubit1, prepared Qubit2, frequency, optionally
    preceded by bias. The outputs replace the two preparation axes with one
    leading axis in gg/ge/eg/ee order. Double Xπ flips each prepared g or e;
    all terminal classes count in the denominator. Use both saved tables if
    requested and usable; a point without retained shots stays NaN.
    """
    corrected = correct and can_correct_readout(stats)
    probabilities, errors = [], []
    q1, q2 = stats.q1, stats.q2
    flipped = product((q1.e, q1.g), (q2.e, q2.g))
    for state, (outcome1, outcome2) in enumerate(flipped):
        # Only the first estimate needs to warn if the saved tables are unusable.
        value, sem = estimate_population(
            outcome1, outcome2, correct=correct if state == 0 else corrected
        )
        prepared1, prepared2 = divmod(state, 2)
        probabilities.append(value[..., prepared1, prepared2, :])
        errors.append(sem[..., prepared1, prepared2, :])
    return np.stack(probabilities), np.stack(errors)


def summarize_dips(fits: tuple[SpectrumFit | str, ...]) -> SpectroscopyAnalysis:
    """Keep the centers, widths and failure reasons of the four results of fit_dips."""
    gg, ge, eg, ee = (
        DipFit(reason=fit)
        if isinstance(fit, str)
        else DipFit(fit.freq, fit.freq_err, fit.fwhm, fit.fwhm_err)
        for fit in fits
    )
    return SpectroscopyAnalysis(gg=gg, ge=ge, eg=eg, ee=ee)


def fit_dips(
    frequencies: NDArray[np.float64],
    probabilities: NDArray[np.float64],
    options: SpectroscopyOptions,
) -> tuple[SpectrumFit | str, ...]:
    """Fit one Lorentzian dip per prepared state, or say why a state has none.

    probabilities is (4, F) in gg/ge/eg/ee order on the F frequencies in MHz.
    NaN points are skipped. Each SpectrumFit describes 1 − probability, so its
    peaks, observed values and evaluate() are dip depths below 1. The states
    are fitted separately with equal weight on every point.
    """
    expected_centers = (
        options.expected_center_gg,
        options.expected_center_ge,
        options.expected_center_eg,
        options.expected_center_ee,
    )
    return tuple(
        _fit_dip(frequencies, probability, expected, options.min_snr)
        for probability, expected in zip(probabilities, expected_centers, strict=True)
    )


def _fit_dip(
    frequencies: NDArray[np.float64],
    probability: NDArray[np.float64],
    expected_mhz: float | None,
    min_snr: float,
) -> SpectrumFit | str:
    measured = np.isfinite(probability)
    if np.count_nonzero(measured) < 6:
        return "Fewer than six measured points"
    try:
        fit = fit_spectrum(
            frequencies[measured],
            1 - probability[measured],
            SpectrumFitOptions(expected_center_mhz=expected_mhz, min_snr=min_snr),
            local_peak=True,
        )
    except NoPeakCandidate:
        if expected_mhz is None:
            return f"No dip passes Min SNR {min_snr:g}"
        return f"No dip near {expected_mhz:.7g}"
    except AnalysisFailed:
        # With a candidate and six points, only the optimizer can fail.
        return "The dip fit did not converge"
    if not np.all(np.isfinite((fit.freq, fit.freq_err, fit.fwhm, fit.fwhm_err))):
        return "The fit has no finite center or width error"
    return fit
