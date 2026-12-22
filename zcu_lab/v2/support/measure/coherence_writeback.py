"""Shared review reasons for a fitted T2."""

from math import isfinite

from zcu_tools.analysis.fitting import FitQuality


def coherence_review_note(
    t2: float, t2_err: float, quality: FitQuality | None, *, allow_limit: bool = False
) -> str | None:
    """Explain why a fitted T2 needs manual selection, or return None.

    Pass T2 and its standard error in µs with the diagnostics of the same fit.
    Preselection requires a positive finite T2 inside the range the scan can
    resolve, a nonnegative finite error/T2 <= 0.5, r2 >= 0.9 and normalized
    residual RMS <= 0.1. Missing or nonfinite metrics need review too. The note
    lists every failed check. allow_limit=True skips the check of the resolvable
    range, for a frequency from the same fit: it stays usable when T2 is longer
    than the scan can resolve. None means these checks passed, not that a
    calibration is physically established.
    """
    reasons = _fit_reasons(quality)
    if (
        not allow_limit
        and quality is not None
        and any(issue.path == "decay_time" for issue in quality.invalid)
    ):
        reasons.append(
            "T2 is at or outside the range this scan can resolve; change the delay range"
        )
    if not isfinite(t2) or t2 <= 0:
        reasons.append("T2 must be finite and positive")
    elif not isfinite(t2_err) or t2_err < 0:
        reasons.append("T2 error must be finite and nonnegative")
    elif t2_err / t2 > 0.5:
        reasons.append(f"T2 relative error={t2_err / t2:.4g} >0.5")
    return "Review required: " + "; ".join(reasons) if reasons else None


def _fit_reasons(quality: FitQuality | None) -> list[str]:
    if quality is None:
        return ["fit quality unavailable"]
    reasons = [
        f"{issue.path}: {issue.reason}"
        for issue in quality.invalid
        if issue.path
        in {"r2", "normalized_residual_rms", "relative_parameter_errors.decay_time"}
    ]
    if quality.r2 is None or not isfinite(quality.r2):
        reasons.append("r² unavailable")
    elif quality.r2 < 0.9:
        reasons.append(f"r²={quality.r2:.4g} <0.9")
    rms = quality.normalized_residual_rms
    if rms is None or not isfinite(rms):
        reasons.append("normalized RMS unavailable")
    elif rms > 0.1:
        reasons.append(f"normalized RMS={rms:.4g} >0.1")
    return reasons
