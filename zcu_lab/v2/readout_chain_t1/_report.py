"""Compact Analyze and recipe report for a readout-chain T1 fit."""

from decimal import Decimal

from pydantic import BaseModel, ConfigDict
from zcu_tools.analysis.readout_chain_t1 import (
    T1B_DISPLAY_SHARE,
    IntervalBound,
    ReadoutChainT1Fit,
    ReadoutChainT1Status,
)

EF_WARNING = "e/f populations not separable; labels uncertain"


class IntervalReport(BaseModel):
    """Finite point estimate and available criterion-difference endpoints."""

    model_config = ConfigDict(allow_inf_nan=False, use_attribute_docstrings=True)

    estimate: float
    """Point estimate in the parent field's units, even without an interval."""
    bound: IntervalBound
    """Interval kind: two-sided 68%, upper or lower 95%, or not determined."""
    low: float | None
    """Lower endpoint in the estimate's units; null for upper_95 or not_determined."""
    high: float | None
    """Upper endpoint in the estimate's units; null for lower_95 or not_determined."""


class ThermalPopulations(BaseModel):
    """Equilibrium populations during the wait, expressed as fractions."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    g: IntervalReport
    """Largest thermal population fraction."""
    e: IntervalReport
    """Second largest thermal population fraction."""
    f: IntervalReport | None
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


class ReadoutChainT1Analysis(BaseModel):
    """Readout-chain T1 analysis shared by Analyze and the recipe, without plot data."""

    model_config = ConfigDict(allow_inf_nan=False, use_attribute_docstrings=True)

    t1_us: IntervalReport
    """Decay time in µs of the largest-amplitude population-correlation mode."""
    t1b_us: IntervalReport | None
    """Decay time in µs of the other mode; null for a two-state model."""
    t1b_share: float | None
    """T1b's fraction of the total absolute mode amplitude; null for two states."""
    t1_order_uncertain: bool
    """Whether the modes exchange amplitude order at an endpoint; false for two states."""
    thermal_populations: ThermalPopulations
    """Equilibrium fractions of the reported states during waits."""
    ef_not_separable: bool
    """Whether the e/f labels could not be separated; false for two states."""
    wait_rates_per_us: dict[str, float]
    """Thermal transition rates in µs⁻¹ by ordered pair; only ge and eg for two states."""
    readout: ReadoutReport
    """Fitted centers, noise, and transitions during and after the readout window."""
    status: ReadoutChainT1Status
    """f detection and model selection outcome."""
    converged: bool
    """True when the first GMM step and the last reported refinement converged.

    If interval search triggered a refit, the last successful refit replaces
    the original second step for this flag.
    """
    two_state_converged: bool | None
    """For three_state, whether the two-state fit that triggered it converged; otherwise null."""
    j: float
    """Dimensionless GMM criterion of the final model."""
    dof: int
    """Degrees of freedom of the final model's criterion, a count."""
    j_line: float
    """Dimensionless detection line for the final model."""
    elapsed_s: float
    """Wall-clock seconds for fitting and interval computation."""

    @property
    def status_text(self) -> str:
        """Describe model selection, then flag excess J and nonconvergence in order."""
        text = {
            ReadoutChainT1Status.TWO_STATE: "Two-state fit (f not detected)",
            ReadoutChainT1Status.THREE_STATE: "Three-state fit (f detected)",
            ReadoutChainT1Status.THREE_STATE_FAILED: (
                "Two-state fit (f detected; three-state fit failed)"
            ),
        }[self.status]
        if self.j > self.j_line:
            text += "; J above the detection line (model may be insufficient)"
        if not self.converged:
            text += "; not converged"
        if (
            self.status == ReadoutChainT1Status.THREE_STATE
            and self.two_state_converged is False
        ):
            text += "; two-state fit not converged before escalation"
        return text


def report_readout_chain_t1(fit: ReadoutChainT1Fit) -> ReadoutChainT1Analysis:
    """Convert a fit to the wire report; raise ValueError for non-finite values."""
    p = fit.thermal_populations
    return ReadoutChainT1Analysis(
        t1_us=IntervalReport.model_validate(fit.t1_us, from_attributes=True),
        t1b_us=(
            None
            if fit.t1b_us is None
            else IntervalReport.model_validate(fit.t1b_us, from_attributes=True)
        ),
        t1b_share=fit.t1b_share,
        t1_order_uncertain=fit.t1_order_uncertain,
        thermal_populations=ThermalPopulations(
            g=IntervalReport.model_validate(p["g"], from_attributes=True),
            e=IntervalReport.model_validate(p["e"], from_attributes=True),
            f=IntervalReport.model_validate(p["f"], from_attributes=True)
            if fit.states == 3
            else None,
        ),
        ef_not_separable=fit.ef_not_separable,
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
        two_state_converged=fit.two_state_converged,
        j=fit.j,
        dof=fit.dof,
        j_line=fit.j_line,
        elapsed_s=fit.elapsed_s,
    )


def result_box(report: ReadoutChainT1Analysis) -> str:
    """Format the lifetime intervals, thermal populations and fit diagnostics."""
    lines = [_interval_text("T1", report.t1_us, "µs")]
    if (
        report.t1b_us is not None
        and report.t1b_share is not None
        and report.t1b_share >= T1B_DISPLAY_SHARE
    ):
        lifetime = _interval_text("T1b", report.t1b_us, "µs")
        lines.append(f"{lifetime}, {report.t1b_share:.0%} of population correlation")
    p = report.thermal_populations
    populations = [_interval_text("g", p.g, "%"), _interval_text("e", p.e, "%")]
    if p.f is not None:
        populations.append(_interval_text("f", p.f, "%"))
    lines.append("Thermal populations: " + ", ".join(populations))
    lines.append(f"Status: {report.status_text}")
    lines.append(
        f"J/dof = {_display(_significant(Decimal(str(report.j)) / report.dof, 3))}"
    )
    if report.ef_not_separable:
        lines.append(EF_WARNING)
    return "\n".join(lines)


def _interval_text(label: str, interval: IntervalReport, unit: str) -> str:
    population = unit == "%"
    scale = 100 if population else 1
    match interval.bound, interval.low, interval.high:
        case IntervalBound.TWO_SIDED_68, float(low), float(high):
            estimate = Decimal(str(interval.estimate)) * scale
            above = _significant(Decimal(str(high)) * scale - estimate, 2)
            below = _significant(estimate - Decimal(str(low)) * scale, 2)
            errors = [error for error in (above, below) if error]
            value = (
                estimate.quantize(min(errors)) if errors else _significant(estimate, 3)
            )
            prefix = label if population else f"{label} ="
            return f"{prefix} {_display(value)} (+{_display(above)}/−{_display(below)}) {unit}"
        case IntervalBound.UPPER_95, None, float(high):
            value = _display(_significant(Decimal(str(high)) * scale, 3))
            return f"{label} ≤ {value} {unit} (one-sided 95%)"
        case IntervalBound.LOWER_95, float(low), None:
            value = _display(_significant(Decimal(str(low)) * scale, 3))
            return f"{label} ≥ {value} {unit} (95% lower limit)"
        case IntervalBound.NOT_DETERMINED, None, None:
            prefix = label if population else f"{label}:"
            return f"{prefix} not determined"
        case _:
            raise ValueError(
                f"{label}: interval endpoints do not match {interval.bound}"
            )


def _significant(value: Decimal, digits: int) -> Decimal:
    if not value:
        return Decimal(0)
    rounded = value.quantize(Decimal(1).scaleb(value.adjusted() - digits + 1))
    # A carry can move the last significant digit to a coarser place.
    return rounded.quantize(Decimal(1).scaleb(rounded.adjusted() - digits + 1))


def _display(value: Decimal) -> str:
    return format(value, "f" if -4 <= value.adjusted() <= 5 else "e")
