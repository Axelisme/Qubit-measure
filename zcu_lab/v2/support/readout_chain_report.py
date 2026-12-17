"""Finite Analyze and recipe fields shared by readout-chain experiments."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, field_validator
from zcu_tools.analysis.readout_chain import ReadoutChainReadout, ReadoutChainStatus

from zcu_lab.v2.support.readout_chain_figures import chain_status_text


class FittedValueReport(BaseModel):
    """Finite point estimate and standard error in the same units."""

    model_config = ConfigDict(
        allow_inf_nan=False, use_attribute_docstrings=True, from_attributes=True
    )

    estimate: float
    """Point estimate in the enclosing field's units."""
    stderr: float
    """Nonnegative standard error, in the estimate's units."""


class ReadoutTransitions(BaseModel):
    """Point estimates of readout-induced transitions by ordered state pair."""

    model_config = ConfigDict(allow_inf_nan=False, use_attribute_docstrings=True)

    during_readout: dict[str, float]
    """Rate × readout window length, dimensionless; only ge and eg for two states."""
    after_readout: dict[str, float]
    """Post-window flip probabilities as fractions; only ge and eg for two states."""


class ReadoutReport(BaseModel):
    """Readout parameters in the fitted state labels and the run's IQ frame."""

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

    @classmethod
    def from_fit(cls, readout: ReadoutChainReadout) -> ReadoutReport:
        """Nest the two readout transition maps for Analyze and recipe output."""
        return cls(
            centers_iq=dict(readout.centers_iq),
            noise_sigma=readout.noise_sigma,
            transitions=ReadoutTransitions(
                during_readout=dict(readout.during_readout),
                after_readout=dict(readout.after_readout),
            ),
        )


class FDetectionReport(BaseModel):
    """Two-state diagnostic used to decide whether to fit three states."""

    model_config = ConfigDict(
        allow_inf_nan=False, use_attribute_docstrings=True, from_attributes=True
    )

    j: float
    """Nonnegative, dimensionless weighted residual of the two-state stage one."""
    line: float
    """Dimensionless detection line; j above it triggers a three-state fit."""


class PulsedChainAnalysis(BaseModel):
    """The common pulsed fit fields without the plot, validated from a fit or JSON."""

    model_config = ConfigDict(
        allow_inf_nan=False, use_attribute_docstrings=True, from_attributes=True
    )

    readout: ReadoutReport
    """Fitted centers, noise, and transitions during and after the readout window."""
    status: ReadoutChainStatus
    """Reported model: two_state if f was not detected, otherwise three_state."""
    converged: bool
    """True if all solves of the reported model converged."""
    j_per_dof: float
    """Weighted curve residual against the per-point transitions per degree of freedom."""
    f_visibility: float | None
    """Distance of f from the g–e segment in noise widths; null for two states."""
    f_detection: FDetectionReport
    """Two-state stage-one residual and detection line."""
    elapsed_s: float
    """Wall-clock fit time in seconds."""

    @field_validator("readout", mode="before")
    @classmethod
    def _nest_readout(cls, readout: object) -> object:
        if isinstance(readout, ReadoutChainReadout):
            return ReadoutReport.from_fit(readout)
        return readout

    @property
    def status_text(self) -> str:
        """Describe the reported model and append a suffix if it did not converge."""
        return chain_status_text(self.status, converged=self.converged)
