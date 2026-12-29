"""Why the Run and workflow Start buttons are disabled, worded the same for both."""

from zcu_tools.gui.app.measure.services.guard import AdmissionDecision


def config_notice(error_count: int) -> str:
    """Return the text beside the button for this many form errors; "" for none."""
    if not error_count:
        return ""
    noun = "field" if error_count == 1 else "fields"
    return f"Config invalid: {error_count} {noun}"


def blocked_reason(
    decision: AdmissionDecision,
    error_count: int,
    *,
    startup_active: bool,
    run_active: bool,
) -> str:
    """Return the button tooltip for its first blocker, or "" when it can start.

    decision is the owner's domain check. error_count is the number of errors
    the forms show; they carry the details, so the tooltip only points there.
    startup_active and run_active say whether the startup script or another
    tab's work holds the hardware.
    """
    repair_hint = "See the configuration form for errors"
    if not decision.allowed:
        invalid = decision.reason == "not_valid" and error_count
        return repair_hint if invalid else decision.message
    if error_count:
        return repair_hint
    if startup_active:
        return "Startup script is running"
    return "Another tab is running" if run_active else ""
