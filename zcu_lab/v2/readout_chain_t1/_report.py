"""Compact Analyze and recipe report for a readout-chain T1 fit."""

from decimal import Decimal, localcontext
from typing import Literal

from pydantic import BaseModel, ConfigDict
from zcu_tools.analysis.readout_chain_t1 import (
    T1B_DISPLAY_SHARE,
    ReadoutChainT1Fit,
    ReadoutChainT1Status,
)


class FittedValueReport(BaseModel):
    """Finite point estimate and standard error in the same units."""

    model_config = ConfigDict(allow_inf_nan=False, use_attribute_docstrings=True)

    estimate: float
    """Point estimate in the enclosing field's units."""
    stderr: float
    """Nonnegative standard error, in the estimate's units."""


class ThermalPopulations(BaseModel):
    """Equilibrium populations during the wait, expressed as fractions."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    g: FittedValueReport
    """Largest thermal population fraction."""
    e: FittedValueReport
    """Second largest thermal population fraction."""
    f: FittedValueReport | None
    """Smallest thermal population fraction; null for a two-state model."""


class ReadoutTransitions(BaseModel):
    """Point estimates of readout-induced transitions by ordered state pair."""

    model_config = ConfigDict(allow_inf_nan=False, use_attribute_docstrings=True)

    during_readout: dict[str, float]
    """Rate × readout window length, dimensionless; only ge and eg for two states."""
    after_readout: dict[str, float]
    """Post-window flip probabilities as fractions; only ge and eg for two states."""


class ReadoutReport(BaseModel):
    """Fitted readout parameters, with states named by their thermal populations."""

    model_config = ConfigDict(allow_inf_nan=False, use_attribute_docstrings=True)

    centers_iq: dict[str, tuple[float, float]]
    """State centers (I, Q) relative to this run's reference mean, in its RMS units.

    Keys are g, e and, for three states, f. Do not compare across runs.
    """
    noise_sigma: float
    """Noise standard deviation per IQ axis in this run's reference RMS units.

    This is a relative value. Do not compare across runs.
    """
    transitions: ReadoutTransitions
    """Dimensionless transitions during and after the readout window."""


class FDetectionReport(BaseModel):
    """Two-state diagnostic used to decide whether to fit three states."""

    model_config = ConfigDict(allow_inf_nan=False, use_attribute_docstrings=True)

    j: float
    """Nonnegative, dimensionless weighted residual of the two-state stage one."""
    line: float
    """Dimensionless detection line; j above it triggers a three-state fit."""


class ReadoutChainT1Analysis(BaseModel):
    """Readout-chain T1 analysis shared by Analyze and the recipe, without plot data."""

    model_config = ConfigDict(allow_inf_nan=False, use_attribute_docstrings=True)

    t1_us: FittedValueReport
    """Positive decay time in µs of the largest-amplitude population-correlation mode."""
    t1b_us: FittedValueReport | None
    """Positive decay time in µs of the other mode; null for a two-state model."""
    t1b_share: float | None
    """T1b's fraction of total absolute mode amplitude, from 0 to 0.5; null for two states."""
    thermal_populations: ThermalPopulations
    """Equilibrium fractions of the reported states during waits."""
    wait_rates_per_us: dict[str, float]
    """Nonnegative thermal transition rates in µs⁻¹ by ordered pair; only ge and eg for two states."""
    readout: ReadoutReport
    """Fitted centers, noise, and transitions during and after the readout window."""
    status: ReadoutChainT1Status
    """Reported model: two_state if f was not detected, otherwise three_state."""
    converged: bool
    """True if all four solves of the reported model converged."""
    j_per_dof: float
    """Nonnegative, dimensionless residual of the relaxation curve per degree of freedom."""
    f_visibility: float | None
    """Distance of the f center from the g–e segment in per-axis noise standard deviations.
    Nonnegative for three states; null for two states.
    """
    f_detection: FDetectionReport
    """Diagnostic from the two-state stage one, even in a three-state report."""
    elapsed_s: float
    """Nonnegative wall-clock time for analysis, in seconds."""

    @property
    def status_text(self) -> str:
        """Describe the reported model and append a suffix if it did not converge."""
        text = {
            ReadoutChainT1Status.TWO_STATE: "Two-state fit (f not detected)",
            ReadoutChainT1Status.THREE_STATE: "Three-state fit (f detected)",
        }[self.status]
        return text if self.converged else f"{text}; not converged"


def report_readout_chain_t1(fit: ReadoutChainT1Fit) -> ReadoutChainT1Analysis:
    """Convert a fit to the wire report; raise ValueError for non-finite report values."""
    p = fit.thermal_populations
    return ReadoutChainT1Analysis(
        t1_us=FittedValueReport.model_validate(fit.t1_us, from_attributes=True),
        t1b_us=(
            None
            if fit.t1b_us is None
            else FittedValueReport.model_validate(fit.t1b_us, from_attributes=True)
        ),
        t1b_share=fit.t1b_share,
        thermal_populations=ThermalPopulations(
            g=FittedValueReport.model_validate(p["g"], from_attributes=True),
            e=FittedValueReport.model_validate(p["e"], from_attributes=True),
            f=FittedValueReport.model_validate(p["f"], from_attributes=True)
            if fit.status == ReadoutChainT1Status.THREE_STATE
            else None,
        ),
        wait_rates_per_us=dict(fit.wait_rates_per_us),
        readout=ReadoutReport(
            centers_iq=dict(fit.readout.centers_iq),
            noise_sigma=fit.readout.noise_sigma,
            transitions=ReadoutTransitions(
                during_readout=dict(fit.readout.during_readout),
                after_readout=dict(fit.readout.after_readout),
            ),
        ),
        status=fit.status,
        converged=fit.converged,
        j_per_dof=fit.j_per_dof,
        f_visibility=fit.f_visibility,
        f_detection=FDetectionReport.model_validate(
            fit.f_detection, from_attributes=True
        ),
        elapsed_s=fit.elapsed_s,
    )


def result_box(report: ReadoutChainT1Analysis) -> str:
    """Format the lifetimes and populations with standard errors, then the diagnostics."""
    lines = [f"T1 = {_plus_minus(report.t1_us, 'µs')}"]
    if (
        report.t1b_us is not None
        and report.t1b_share is not None
        and report.t1b_share >= T1B_DISPLAY_SHARE
    ):
        lifetime = _plus_minus(report.t1b_us, "µs")
        lines.append(
            f"T1b = {lifetime}, {report.t1b_share:.0%} of population correlation"
        )
    p = report.thermal_populations
    populations = [f"g {_plus_minus(p.g, '%')}", f"e {_plus_minus(p.e, '%')}"]
    if p.f is not None:
        populations.append(f"f {_plus_minus(p.f, '%')}")
    lines.append("Thermal populations: " + ", ".join(populations))
    lines.append(f"Status: {report.status_text}")
    lines.append(f"J/dof = {_display(_significant(Decimal(str(report.j_per_dof)), 3))}")
    if report.f_visibility is not None:
        lines.append(f"f visibility V = {report.f_visibility:.2f}")
    return "\n".join(lines)


def _plus_minus(fitted: FittedValueReport, unit: Literal["µs", "%"]) -> str:
    scale = 100 if unit == "%" else 1
    estimate = Decimal(str(fitted.estimate)) * scale
    stderr = _significant(Decimal(str(fitted.stderr)) * scale, 2)
    if not stderr:
        value = _significant(estimate, 3)
    else:
        place = int(stderr.as_tuple().exponent)
        if unit == "µs" and estimate:
            # Keep at least two significant digits even for poorly determined lifetimes.
            place = min(place, int(_significant(estimate, 2).as_tuple().exponent))
        with localcontext() as ctx:
            # A tiny error can require more decimal places than the default precision.
            ctx.prec = max(ctx.prec, estimate.adjusted() - place + 2)
            value = estimate.quantize(Decimal(1).scaleb(place))
    return f"{_display(value)} ± {_display(stderr)} {unit}"


def _significant(value: Decimal, digits: int) -> Decimal:
    if not value:
        return Decimal(0)
    rounded = value.quantize(Decimal(1).scaleb(value.adjusted() - digits + 1))
    # A carry can move the last significant digit to a coarser place.
    return rounded.quantize(Decimal(1).scaleb(rounded.adjusted() - digits + 1))


def _display(value: Decimal) -> str:
    return format(value, "f" if -4 <= value.adjusted() <= 5 else "e")
