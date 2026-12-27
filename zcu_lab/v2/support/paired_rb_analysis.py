"""Analysis options and the CZ error estimate shared by both paired RB experiments."""

from dataclasses import dataclass

from pydantic import Field
from zcu_tools.cfg_model import ConfigBase


class RBOptions(ConfigBase):
    """How to turn counts into a CZ error and its interval.

    readout_correction uses both qubits' saved confusion matrices when usable in
    standard RB. Heralded RB uses its circle calibrations from cfg. bootstrap_samples
    is how many times whole random sequences are drawn again, at least 100. bootstrap_seed
    starts that draw and is unrelated to the measured sequence seeds.
    """

    bootstrap_samples: int = Field(default=1000, ge=100)
    bootstrap_seed: int = Field(default=42, ge=0)
    readout_correction: bool = True


@dataclass(frozen=True)
class RBEstimate:
    """Unitless d=4 RB estimates, conditional on the exponential decay model.

    p_reference/p_interleaved are per random Clifford (plus CZ for interleaved).
    reference_epc=3/4*(1-p_reference). gate_error=3/4*(1-p_i/p_r), not clipped.
    error_ci_low/error_ci_high is the 95% paired-seed percentile interval.
    n_paired_seeds counts seeds with complete curves in both arms.
    bootstrap_successes counts valid resampled fits; warning describes ratio
    and model limitations. No field asserts calibrated physical fidelity.
    """

    p_reference: float
    p_interleaved: float
    reference_epc: float
    gate_error: float
    error_ci_low: float
    error_ci_high: float
    n_paired_seeds: int
    bootstrap_successes: int
    warning: str


def cz_error(p_reference: float, p_interleaved: float) -> float:
    """Return the d=4 error of the added CZ, negative if its arm decays more slowly."""
    return 0.75 * (1 - p_interleaved / p_reference)


def rb_estimate(
    p_reference: float,
    p_interleaved: float,
    *,
    error_ci: tuple[float, float],
    n_paired_seeds: int,
    bootstrap_successes: int,
) -> RBEstimate:
    """Convert both arms' decays per random Clifford to d=4 errors.

    error_ci is the (low, high) 95% interval of the CZ error from bootstrap_successes
    fits to resampled sequences. A negative error is kept and named in warning.
    """
    error = cz_error(p_reference, p_interleaved)
    warning = (
        "Statistical CI only; gate-dependent/coherent noise can bias the IRB ratio."
    )
    if error < 0:
        warning += " Interleaved decay exceeds reference: negative error estimate retained, not clipped."
    return RBEstimate(
        p_reference=p_reference,
        p_interleaved=p_interleaved,
        reference_epc=0.75 * (1 - p_reference),
        gate_error=error,
        error_ci_low=error_ci[0],
        error_ci_high=error_ci[1],
        n_paired_seeds=n_paired_seeds,
        bootstrap_successes=bootstrap_successes,
        warning=warning,
    )
