"""Count-derived return types and weighted duration cosine fits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.fitting import compute_fit_quality
from zcu_tools.analysis.fitting.quality import FitQuality
from zcu_tools.analysis.fitting.rabi import fit_rabi
from zcu_tools.analysis.fitting.shared import FitTrace, ParameterSpec, fit_shared


@dataclass(frozen=True)
class ReturnData:
    """Return probability of the chosen terminal outcome and its fit eligibility.

    All arrays are (Nc,Nd): scan coordinate, then duration. values may leave
    0 to 1 after readout correction. complete marks points with finite, positive
    counts from completed rounds. errors holds standard errors: positive at
    complete points, infinite where a measured point kept no shots, and NaN where
    it was not measured.
    """

    values: NDArray[np.float64]
    complete: NDArray[np.bool_]
    errors: NDArray[np.float64]


@dataclass(frozen=True)
class RabiRate:
    """One complete duration-slice cosine fit in MHz, or an explicit failure.

    rate is None when unresolved; reason explains why. uncertainty is the finite
    frequency standard error, not an acceptance threshold. parameters holds the
    cosine's offset, signed contrast, positive frequency (MHz), and phase at zero
    duration (deg), or None on failure. It retains a finite rejected low-rate fit
    for display. covariance is 4×4 in the order of parameters, with zeros for a
    fixed phase, and None whenever parameters is None. quality reports diagnostics
    calculated on the actual fit observations. decay_time (µs) is the 1/e time of
    the contrast, or None if the fit had no decay or failed.
    """

    rate: float | None
    uncertainty: float | None
    reason: str | None
    parameters: tuple[float, float, float, float] | None
    covariance: NDArray[np.float64] | None
    quality: FitQuality | None
    decay_time: float | None = None


def fit_duration_rates(
    durations: NDArray[np.float64],
    answer: ReturnData,
    *,
    fit_phase: bool = True,
    decay: bool = False,
) -> tuple[RabiRate, ...]:
    """Fit complete regular duration slices with a cosine.

    fit_phase=False holds the phase at zero duration at 0 degrees; the contrast
    then turns negative if the return is lowest at zero duration. decay=True lets
    the contrast fall exponentially around a constant offset. A fitted rate below
    1/actual saved duration span is unresolved. No automatic
    Nyquist, contrast/sigma, frequency/sigma, chi-square or fidelity gate is used.
    Numerical failure, zero contrast or nonfinite uncertainty produces a reason,
    not a zero rate or optimizer fallback. No incomplete trace is fitted.
    """
    return tuple(
        _fit_duration_rate(
            durations,
            values,
            errors,
            complete=bool(complete.all()),
            fit_phase=fit_phase,
            decay=decay,
        )
        for values, complete, errors in zip(
            answer.values, answer.complete, answer.errors, strict=True
        )
    )


def _duration_fit_reason(
    durations: NDArray[np.float64], values: NDArray[np.float64], *, complete: bool
) -> str | None:
    if not complete:
        return "Incomplete duration trace"
    if len(durations) <= 4 or np.ptp(durations) == 0:
        return "Need more than four distinct duration samples"
    if not np.allclose(np.diff(durations), durations[1] - durations[0]):
        return "Cosine fit requires regularly spaced durations"
    if np.ptp(values) == 0:
        return "Zero return contrast: Rabi rate undefined"
    return None


def _fit_duration_rate(
    durations: NDArray[np.float64],
    values: NDArray[np.float64],
    errors: NDArray[np.float64],
    *,
    complete: bool,
    fit_phase: bool,
    decay: bool,
) -> RabiRate:
    reason = (
        "No accepted shots at one or more durations"
        if np.isinf(errors).any()
        else _duration_fit_reason(durations, values, complete=complete)
    )
    if reason:
        return RabiRate(None, None, reason, None, None, None)
    names = ("offset", "contrast", "frequency", "phase_deg")
    if decay:
        names += ("decay_time",)
    span = float(np.ptp(durations))
    try:
        # fit_rabi guesses the phase at the first sample. Counting time from there
        # keeps that guess right when the scan starts late in a turn.
        seed = fit_rabi(durations - durations[0], values, decay=False)
        offset, contrast, seed_rate, first_phase = map(float, seed.params)
        phase = first_phase - 360 * seed_rate * float(durations[0])
        if not fit_phase:
            # Holding the phase at 0 leaves only this part of the oscillation.
            contrast *= float(np.cos(np.deg2rad(phase)))
            phase = 0.0
        specs = [
            ParameterSpec("offset", offset),
            ParameterSpec("contrast", contrast),
            ParameterSpec("frequency", seed_rate),
            ParameterSpec("phase_deg", phase, fixed=not fit_phase),
        ]
        if decay:
            # A decay within one sample cannot be seen, nor one far beyond the scan.
            limits = (span / (len(durations) - 1), 1000 * span)
            specs.append(ParameterSpec("decay_time", span, limits=limits))
        weighted = fit_shared(
            [FitTrace(durations, values, cosine, names, errors)], specs
        )
        if not weighted.diagnostics.valid:
            raise ValueError("Weighted cosine fit failed")
        parameters = np.array([weighted.values[name] for name in names])
        covariance = weighted.covariance
        frequency = float(parameters[2])
        error = float(np.sqrt(covariance[2, 2]))
        fitted = cosine(durations, *parameters)
    except (
        AnalysisFailed,
        ValueError,
        RuntimeError,
        ZeroDivisionError,
        FloatingPointError,
        OverflowError,
    ) as exc:
        return RabiRate(None, None, f"Cosine fit failed: {exc}", None, None, None)
    quality = compute_fit_quality(
        values,
        fitted,
        dict(zip(names, parameters, strict=True)),
        covariance,
        fixed_parameters=() if fit_phase else ("phase_deg",),
    )
    if (
        not np.all(np.isfinite(parameters))
        or not np.all(np.isfinite(covariance))
        or not np.all(np.isfinite(fitted))
        or np.any(np.diag(covariance) < 0)
        or not np.isfinite(error)
    ):
        return RabiRate(
            None, None, "Nonfinite fit or unavailable uncertainty", None, None, quality
        )
    if parameters[1] == 0 or frequency <= 0:
        return RabiRate(
            None,
            None,
            "Degenerate cosine: zero contrast or no positive frequency",
            None,
            None,
            quality,
        )
    model = (
        float(parameters[0]),
        float(parameters[1]),
        frequency,
        float(parameters[3]),
    )
    decay_time = float(parameters[4]) if decay else None
    # The callers use the four cosine parameters; their errors include the decay's.
    covariance = covariance[:4, :4]
    minimum_rate = 1 / span
    if frequency < minimum_rate:
        return RabiRate(
            None,
            None,
            f"Fitted rate {frequency:.4g} MHz < {minimum_rate:.4g} MHz (inverse duration span)",
            model,
            covariance,
            quality,
            decay_time,
        )
    return RabiRate(frequency, error, None, model, covariance, quality, decay_time)


def cosine(
    xs: NDArray[np.float64],
    offset: float,
    contrast: float,
    frequency: float,
    phase_deg: float,
    decay_time: float = np.inf,
) -> NDArray[np.float64]:
    """Cosine in inverse-x frequency and degree phase, undamped by default.

    decay_time is the 1/e time of the contrast in units of xs.
    """
    return offset + contrast * np.exp(-xs / decay_time) * np.cos(
        2 * np.pi * frequency * xs + np.deg2rad(phase_deg)
    )
