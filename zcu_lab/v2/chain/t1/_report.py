"""Compact Analyze and recipe report for a readout-chain T1 fit."""

from pydantic import BaseModel, ConfigDict
from zcu_tools.analysis.readout_chain import ReadoutChainStatus
from zcu_tools.analysis.readout_chain_t1 import T1B_DISPLAY_SHARE, ReadoutChainT1Fit

from zcu_lab.v2.support.readout_chain_figures import (
    chain_diagnostic_lines,
    chain_status_text,
    format_chain_scalar,
    format_chain_value,
)
from zcu_lab.v2.support.readout_chain_report import (
    FDetectionReport,
    FittedValueReport,
    ReadoutReport,
)


class ThermalPopulations(BaseModel):
    """Equilibrium populations during the wait, expressed as fractions."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    g: FittedValueReport
    """Largest thermal population fraction."""
    e: FittedValueReport
    """Second largest thermal population fraction."""
    f: FittedValueReport | None
    """Smallest thermal population fraction; null for a two-state model."""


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
    status: ReadoutChainStatus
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
        return chain_status_text(self.status, converged=self.converged)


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
            if fit.status == ReadoutChainStatus.THREE_STATE
            else None,
        ),
        wait_rates_per_us=dict(fit.wait_rates_per_us),
        readout=ReadoutReport.from_fit(fit.readout),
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
    lines = [
        f"T1 = {format_chain_value(report.t1_us.estimate, report.t1_us.stderr, 'µs')}"
    ]
    if (
        report.t1b_us is not None
        and report.t1b_share is not None
        and report.t1b_share >= T1B_DISPLAY_SHARE
    ):
        lifetime = format_chain_value(
            report.t1b_us.estimate, report.t1b_us.stderr, "µs"
        )
        share = format_chain_scalar(100 * report.t1b_share)
        lines.append(f"T1b = {lifetime}, {share}% of population correlation")
    p = report.thermal_populations
    populations = [
        f"{label} {format_chain_value(100 * value.estimate, 100 * value.stderr, '%')}"
        for label, value in (("g", p.g), ("e", p.e), ("f", p.f))
        if value is not None
    ]
    lines.append("Thermal populations: " + ", ".join(populations))
    lines.extend(
        chain_diagnostic_lines(
            report.status_text, report.j_per_dof, report.f_visibility
        )
    )
    return "\n".join(lines)
