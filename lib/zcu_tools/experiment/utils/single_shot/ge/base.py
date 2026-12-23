"""Fit paired g/e single-shot histograms and return the calibration as numbers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from pydantic.dataclasses import dataclass as pydantic_dataclass
from scipy.special import erfc

from zcu_tools.analysis.fitting import FitQuality, compute_fit_quality
from zcu_tools.analysis.fitting.singleshot import (
    calc_population_pdf,
    fit_singleshot,
    fit_singleshot_p0,
    gauss_func,
)

type PreparedIQ = (
    NDArray[np.complex128] | tuple[NDArray[np.complex128], NDArray[np.complex128]]
)
"""Raw shots prepared in g, then in e: a (2, N) array, or two 1-D arrays of any lengths."""


class GENumericalError(RuntimeError):
    """GE fitting or classification failed numerically; __cause__ is the original error.

    Callers may isolate this failure per dataset.
    """


def rotate(
    I_orig: NDArray[np.float64], Q_orig: NDArray[np.float64], theta: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    I_new = I_orig * np.cos(theta) - Q_orig * np.sin(theta)
    Q_new = I_orig * np.sin(theta) + Q_orig * np.cos(theta)
    return I_new, Q_new


def hist(
    Ig: NDArray[np.float64], Ie: NDArray[np.float64], numbins: int | str = "auto"
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the g and e fractions per bin and their N+1 common edges.

    Each preparation is normalized by its own shot count, so both weigh the same.
    """
    I_tot = np.concatenate((Ie, Ig))
    xlims = (np.min(I_tot).item(), np.max(I_tot).item())
    bins = np.histogram_bin_edges(I_tot, bins=numbins)
    ng, *_ = np.histogram(Ig, bins=bins, range=xlims)
    ne, *_ = np.histogram(Ie, bins=bins, range=xlims)
    return ng / np.sum(ng), ne / np.sum(ne), bins


def fidelity_func(tp: float, tn: float, fp: float, fn: float) -> float:
    # this method calculates fidelity as (Ngg+Nee)/N = Ngg/N + Nee/N=(0.5N-Nge)/N + (0.5N-Neg)/N = 1-(Nge+Neg)/N
    if (tp + fn) > (tn + fp):
        return (tp + fn) / (tp + tn + fp + fn)
    return (tn + fp) / (tp + tn + fp + fn)


def calc_fidelity(
    ng: NDArray[np.float64], ne: NDArray[np.float64], bins: NDArray[np.float64]
) -> tuple[float, float]:
    """Return empirical preparation-assignment fidelity and its threshold edge.

    ng/ne are normalized histogram masses, shape (N,), for equally weighted
    preparations. bins contains their common increasing N+1 edges in the same
    units as the projected IQ. Select the edge maximizing cumulative contrast.
    Score both possible label orientations and return the larger correct fraction;
    swapping preparation rows or reflecting the axis preserves that score.
    The threshold is bins[split]: histogram entries [:split] lie below it,
    entries [split:] above.
    This score includes preparation mixing and is not pure-state readout fidelity.
    """
    cum_ng, cum_ne = np.cumsum(ng), np.cumsum(ne)
    contrast = np.abs(2 * (cum_ng - cum_ne) / (ng.sum() + ne.sum()))
    tind = contrast.argmax()

    split = tind + 1
    tp, fp = ng[split:].sum(), ne[split:].sum()
    tn, fn = ng[:split].sum(), ne[:split].sum()
    fid = fidelity_func(tp, tn, fp, fn)

    return fid, float(bins[split])


def calc_ideal_fidelity(sg: float, se: float, s: float) -> float:
    # The distance between the centers of the two Gaussians
    distance = np.abs(sg - se)

    if np.isclose(s, 0):
        return 1.0 if not np.isclose(distance, 0) else 0.5

    p_error = 0.5 * erfc(distance / (2 * np.sqrt(2) * s))

    tp = p_error
    fn = p_error
    tn = 1 - p_error
    fp = 1 - p_error

    return fidelity_func(tp=tp, tn=tn, fp=fp, fn=fn)


@dataclass(frozen=True)
class RatioEstimate:
    """A readout length / T1 ratio, dimensionless.

    fixed is True when the fit held value instead of estimating it.
    standard_error is the absolute one-sigma error, or None for a fixed value or
    when the covariance gives no positive finite error.
    """

    value: float
    standard_error: float | None
    fixed: bool


@dataclass(frozen=True)
class PreparationHistogram:
    """One preparation's histogram and model, as fraction of shots per bin.

    Every array has one entry per bin. fitted is the full model, including decay
    during readout. ground_component and excited_component are the g and e
    Gaussians weighted by this preparation's populations, without that decay.
    """

    observed: NDArray[np.float64]
    fitted: NDArray[np.float64]
    ground_component: NDArray[np.float64]
    excited_component: NDArray[np.float64]


@dataclass(frozen=True)
class GEHistogram:
    """Both preparations on shared bins along the projected I axis.

    bins holds the N+1 increasing edges in rotated IQ units.
    """

    bins: NDArray[np.float64]
    ground: PreparationHistogram
    excited: PreparationHistogram


@dataclass(frozen=True)
class GEFit:
    """GE calibration and diagnostics from paired prepared-state histograms.

    IQ quantities use the units of the input shots.

    Attributes:
        fidelity: Prepared-label assignment at the best histogram edge. It
            includes preparation mixing and is not pure-state readout fidelity.
        ideal_fidelity: Assignment expected from the two fitted Gaussians alone.
        populations: (2, 2) fitted g/e populations; rows are the g and e
            preparations. Unreliable when the histogram quality is poor.
        theta: Rotation in radians; multiply IQ by exp(1j * theta) to project.
        threshold: Selected histogram edge on the projected I axis.
        width: Fitted Gaussian standard deviation shared by g and e.
        g_center, e_center: Fitted centers in the original IQ frame.
        length_ratio: Joint readout length / T1 when identifiable, else None.
            None means a free fit whose relative standard error is missing or
            exceeds GEFitOptions.length_ratio_max_relative_error.
        joint_length_ratio: The same joint ratio regardless of identifiability.
        preparation_length_ratios: Ratios refined separately for the g and e
            preparations, or None when align_t1 made both share the joint ratio.
        snr: Fitted center separation divided by width.
        snr_standard_error: First-order absolute error from the full joint
            covariance, or None when it gives no positive finite error.
        fit_quality: Diagnostics of the "joint", "ground" and "excited" fits.
        histogram: The fitted histograms, enough to draw the diagnostic.
    """

    fidelity: float
    ideal_fidelity: float
    populations: NDArray[np.float64]
    theta: float
    threshold: float
    width: float
    g_center: complex
    e_center: complex
    length_ratio: float | None
    joint_length_ratio: RatioEstimate
    preparation_length_ratios: tuple[RatioEstimate, RatioEstimate] | None
    snr: float
    snr_standard_error: float | None
    fit_quality: Mapping[str, FitQuality]
    histogram: GEHistogram


@pydantic_dataclass(frozen=True)
class GEFitOptions:
    """Controls of the shared paired-histogram fit.

    numbins defaults to NumPy's automatic histogram bins. length_ratio,
    init_p0_g, init_p0_e and avg_p optionally fix the joint model's readout/T1
    ratio, preparation populations and average population; None fits each value.
    align_t1 defaults to sharing the joint readout/T1 ratio in the two
    population refinements.
    length_ratio_max_relative_error is a dimensionless, finite, positive
    threshold on the joint relative standard error sigma/|p|. A missing error
    estimate or sigma/|p| above the threshold makes the reported length_ratio
    None; a fixed length_ratio bypasses this check. The default 1.0 corresponds
    to fit_tools' sigma(ln p) > 1 weak-parameter rule. Nonpositive or nonfinite
    thresholds raise ValidationError at construction.
    """

    numbins: int | str = "auto"
    length_ratio: float | None = None
    init_p0_g: float | None = None
    init_p0_e: float | None = None
    avg_p: float | None = None
    align_t1: bool = True
    length_ratio_max_relative_error: float = Field(
        default=1.0, gt=0.0, allow_inf_nan=False
    )


def fit_ge(
    signals: PreparedIQ,
    classify_func: Callable[
        [
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        dict[str, Any],
    ],
    *,
    options: GEFitOptions | None = None,
) -> GEFit:
    """Fit raw IQ of the g and e preparations along the axis classify_func selects.

    classify_func takes Ig, Qg, Ie, Qe and returns the rotation as {"theta": radians}.
    The two preparations may hold different numbers of shots; each histogram is
    normalized by its own count, so both weigh the same in the fit. Shots must
    be finite.

    Rotation, histogram fitting, population/center validation and fidelity
    calculations translate ValueError, RuntimeError, ArithmeticError and
    numpy.linalg.LinAlgError into GENumericalError with the original cause.
    """
    options = GEFitOptions() if options is None else options
    (Ig, Qg), (Ie, Qe) = ((shots.real, shots.imag) for shots in signals)

    try:
        # Calculate the angle of rotation
        theta = classify_func(Ig, Qg, Ie, Qe)["theta"]
        theta = (theta + np.pi / 2) % np.pi - np.pi / 2

        # Rotate the IQ data
        (Ig, Qg), (Ie, Qe) = rotate(Ig, Qg, theta), rotate(Ie, Qe, theta)

        g_pdfs, e_pdfs, bins = hist(Ig, Ie, options.numbins)

        xs = 0.5 * (bins[:-1] + bins[1:])

        ge_params, joint_covariance = fit_singleshot(
            xs,
            g_pdfs,
            e_pdfs,
            fixedparams=[
                None,
                None,
                None,
                options.init_p0_g,
                options.init_p0_e,
                options.avg_p,
                options.length_ratio,
            ],
        )
        sg, se, s, joint_p0_gg, joint_p0_ge, p_avg, length_ratio = ge_params
        (p0_gg, p0_ge, l_ratio_g), ground_covariance = fit_singleshot_p0(
            xs,
            g_pdfs,
            joint_p0_gg,
            joint_p0_ge,
            ge_params=ge_params,
            fit_length_ratio=not options.align_t1,
        )
        (p0_eg, p0_ee, l_ratio_e), excited_covariance = fit_singleshot_p0(
            xs,
            e_pdfs,
            joint_p0_ge,
            joint_p0_gg,
            ge_params=ge_params,
            fit_length_ratio=not options.align_t1,
        )
        populations = np.array([[p0_gg, p0_ge], [p0_eg, p0_ee]])
        if (
            not np.isfinite(populations).all()
            or np.any(populations < 0)
            or np.any(populations.sum(axis=1) > 1.0 + 1e-12)
        ):
            raise ValueError(
                "GE fit returned invalid populations; calibration is unavailable"
            )

        fit_g_pdfs = calc_population_pdf(xs, sg, se, s, p0_gg, p0_ge, p_avg, l_ratio_g)
        fit_e_pdfs = calc_population_pdf(xs, sg, se, s, p0_eg, p0_ee, p_avg, l_ratio_e)
        # Joint parameters describe the original paired histogram model, not the
        # independently refined populations used for the final plotted PDFs.
        joint_g_pdfs = calc_population_pdf(xs, *ge_params)
        joint_e_pdfs = calc_population_pdf(
            xs, sg, se, s, joint_p0_ge, joint_p0_gg, p_avg, length_ratio
        )
        fit_quality = {
            "joint": compute_fit_quality(
                np.concatenate([g_pdfs, e_pdfs]),
                np.concatenate([joint_g_pdfs, joint_e_pdfs]),
                dict(
                    zip(
                        ("sg", "se", "s", "p0_g", "p0_e", "p_avg", "length_ratio"),
                        ge_params,
                        strict=True,
                    )
                ),
                joint_covariance,
            ),
            "ground": compute_fit_quality(
                g_pdfs,
                fit_g_pdfs,
                {"p0_g": p0_gg, "p0_e": p0_ge, "length_ratio": l_ratio_g},
                ground_covariance,
            ),
            "excited": compute_fit_quality(
                e_pdfs,
                fit_e_pdfs,
                {"p0_g": p0_eg, "p0_e": p0_ee, "length_ratio": l_ratio_e},
                excited_covariance,
            ),
        }
        identifiable_length_ratio = _identifiable_length_ratio(
            length_ratio, fit_quality["joint"], options
        )
        rotated_g_center = _estimate_rotated_center(Ig, Qg, sg, s)
        rotated_e_center = _estimate_rotated_center(Ie, Qe, se, s)

        if (
            not np.isfinite([rotated_g_center, rotated_e_center, s]).all()
            or s <= 0
            or np.isclose(rotated_g_center, rotated_e_center)
        ):
            raise ValueError(
                "GE fit returned invalid centers or width; calibration is unavailable"
            )
        fid, threshold = calc_fidelity(g_pdfs, e_pdfs, bins)
        ideal_fid = calc_ideal_fidelity(sg, se, s)

    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise GENumericalError(str(exc)) from exc

    centers = (
        rotated_g_center * np.exp(-1j * theta),
        rotated_e_center * np.exp(-1j * theta),
    )
    joint_ratio = RatioEstimate(
        length_ratio,
        None
        if options.length_ratio is not None
        else _length_ratio_standard_error(joint_covariance),
        fixed=options.length_ratio is not None,
    )
    # With zero decay the per-preparation fits also hold the ratio fixed.
    held = options.length_ratio == 0.0
    preparation_ratios = (
        None
        if options.align_t1
        else (
            RatioEstimate(
                l_ratio_g,
                None if held else _length_ratio_standard_error(ground_covariance),
                fixed=held,
            ),
            RatioEstimate(
                l_ratio_e,
                None if held else _length_ratio_standard_error(excited_covariance),
                fixed=held,
            ),
        )
    )
    snr, snr_error = _fitted_snr(sg, se, s, joint_covariance[:3, :3])
    ground_gauss, excited_gauss = gauss_func(xs, sg, s), gauss_func(xs, se, s)
    return GEFit(
        fidelity=fid,
        ideal_fidelity=ideal_fid,
        populations=populations,
        theta=theta,
        threshold=threshold,
        width=s,
        g_center=centers[0],
        e_center=centers[1],
        length_ratio=identifiable_length_ratio,
        joint_length_ratio=joint_ratio,
        preparation_length_ratios=preparation_ratios,
        snr=snr,
        snr_standard_error=snr_error,
        fit_quality=fit_quality,
        histogram=GEHistogram(
            bins,
            PreparationHistogram(
                g_pdfs, fit_g_pdfs, p0_gg * ground_gauss, p0_ge * excited_gauss
            ),
            PreparationHistogram(
                e_pdfs, fit_e_pdfs, p0_eg * ground_gauss, p0_ee * excited_gauss
            ),
        ),
    )


def _length_ratio_standard_error(covariance: NDArray[np.float64]) -> float | None:
    # The length ratio is the last parameter in both histogram models.
    variance = float(covariance[-1, -1])
    return math.sqrt(variance) if math.isfinite(variance) and variance > 0.0 else None


def _fitted_snr(
    sg: float, se: float, width: float, covariance: NDArray[np.float64]
) -> tuple[float, float | None]:
    """Return |se - sg| / width and its first-order error from (sg, se, width) covariance."""
    separation = se - sg
    ratio = abs(separation) / width
    if (
        separation == 0.0
        or not np.isfinite(covariance).all()
        or np.any(covariance.diagonal() < 0.0)
    ):
        return ratio, None

    slope = math.copysign(1.0, separation) / width
    gradient = np.array([-slope, slope, -ratio / width])
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        variance = float(gradient @ covariance @ gradient)
    if not math.isfinite(variance) or variance <= 0.0:
        return ratio, None
    return ratio, math.sqrt(variance)


def _identifiable_length_ratio(
    fitted_ratio: float, joint_quality: FitQuality, options: GEFitOptions
) -> float | None:
    """Preserve fixed ratios; apply the joint relative-error threshold to free fits."""
    if options.length_ratio is not None:
        return options.length_ratio
    relative_error = joint_quality.relative_parameter_errors["length_ratio"]
    if (
        relative_error is None
        or relative_error > options.length_ratio_max_relative_error
    ):
        return None
    return fitted_ratio


def _estimate_rotated_center(
    values: NDArray[np.float64],
    quadratures: NDArray[np.float64],
    center: float,
    width: float,
) -> complex:
    """Estimate the orthogonal median using IQ samples within two fitted widths."""
    mask = (values > center - 2 * width) & (values < center + 2 * width)
    if not mask.any():
        raise ValueError("GE fit centers have no supporting IQ samples")
    return complex(center + 1j * np.median(quadratures[mask]))
