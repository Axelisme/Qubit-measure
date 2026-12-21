"""Reasons to review a GE calibration by hand before writing it back."""

import math
from collections.abc import Mapping

from zcu_tools.analysis.fitting import FitQuality

from zcu_lab.v2.support.singleshot.center_quality import (
    ge_center_relative_error_reasons,
)


def ge_calibration_review_note(
    fit_quality: Mapping[str, FitQuality] | None,
) -> str | None:
    """Explain why fitted GE centers should not be preselected for writeback.

    fit_quality is the GE fit's diagnostics by name; only "joint" is used. Its
    histogram fit must have r2 >=0.9, normalized residual RMS <=0.1, relative
    width (s) error <=0.5, and relative center errors (sg and se) each <=0.5.
    A required metric blocks preselection if it is missing, nonfinite, or
    itself marked invalid. For a finite center error marked invalid, the note
    gives the reason, value, and required limit. An issue on standard_errors.sg
    or standard_errors.se alone does not block preselection. A relative center
    error of 0.0 does not establish center precision. None means these checks
    passed, not that preparation or pure-state readout fidelity was established.
    """
    quality = None if fit_quality is None else fit_quality.get("joint")
    if quality is None:
        return "Review required: joint histogram quality unavailable"
    reasons = [
        f"joint {issue.path}: {issue.reason}"
        for issue in quality.invalid
        if issue.path
        in {"r2", "normalized_residual_rms", "relative_parameter_errors.s"}
    ]
    if quality.r2 is None or not math.isfinite(quality.r2):
        reasons.append("joint r² unavailable")
    elif quality.r2 < 0.9:
        reasons.append(f"joint r²={quality.r2:.4g} <0.9")
    rms = quality.normalized_residual_rms
    if rms is None or not math.isfinite(rms):
        reasons.append("joint normalized RMS unavailable")
    elif rms > 0.1:
        reasons.append(f"joint normalized RMS={rms:.4g} >0.1")
    width_error = quality.relative_parameter_errors.get("s")
    if width_error is None or not math.isfinite(width_error):
        reasons.append("relative width error unavailable")
    elif width_error > 0.5:
        reasons.append(f"relative width error={width_error:.4g} >0.5")
    reasons.extend(ge_center_relative_error_reasons(quality))
    return "Review required: " + "; ".join(reasons) if reasons else None


def ge_post_review_note(
    fit_quality: Mapping[str, FitQuality] | None, condition_number: float
) -> str | None:
    """Explain why a GE radius and 3×3 matrix should not be preselected.

    Require the fit checks of ge_calibration_review_note and a finite,
    dimensionless matrix condition number <=10. Manual draft selection remains
    possible; None means the checks passed, not that the correction is reliable.
    """
    primary_note = ge_calibration_review_note(fit_quality)
    reasons = [] if primary_note is None else [primary_note]
    if not math.isfinite(condition_number):
        reasons.append("post condition number unavailable")
    elif condition_number > 10:
        reasons.append(f"post condition number={condition_number:.4g} >10")
    return "; ".join(reasons) if reasons else None
