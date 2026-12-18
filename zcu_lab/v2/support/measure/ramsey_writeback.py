"""Shared review reasons for a Ramsey frequency correction."""

from math import isfinite


def ramsey_frequency_review_note(
    *, applied_detune: float, fringe_frequency: float, fringe_error: float | None = None
) -> str | None:
    """Explain why a source carrier + ramp − fringe candidate needs review.

    Pass the signed realized phase ramp and the unsigned fitted fringe rate in
    MHz. Pass its standard error in MHz, or omit it if the caller already has
    its own uncertainty check. Return all applicable reasons: the fringe
    exceeds the ramp, or the supplied error is nonfinite or exceeds the
    fringe. Return None if none apply. Passing these checks does not establish
    the sign of the detuning.
    """
    reasons: list[str] = []
    if fringe_frequency > applied_detune:
        reasons.append(
            f"Fringe frequency ({fringe_frequency:.4g} MHz) exceeds the applied phase "
            f"ramp ({applied_detune:.4g} MHz); verify the detuning sign"
        )
    if fringe_error is not None:
        if not isfinite(fringe_error):
            reasons.append("Fringe standard error is not finite")
        elif fringe_error > fringe_frequency:
            reasons.append(
                f"Fringe standard error ({fringe_error:.4g} MHz) exceeds the fringe "
                f"frequency ({fringe_frequency:.4g} MHz)"
            )
    return "; ".join(reasons) if reasons else None
