"""Translate low-level exceptions into friendly, actionable UI messages.

Pure functions (no Qt), shared by the windows/panels that surface errors. Each
maps the common ways an action fails to a clear "what went wrong + how to fix it"
message, and keeps the raw error on a ``Details:`` line for the curious (the full
traceback is already in the debug log). The message *skeleton* (rule ladder +
``Details:`` tail + the fit→IO redirect) is the shared ``gui.error_messages``
framework; the fluxdep-specific domain rules live here.
"""

from __future__ import annotations

import os

from zcu_tools.gui.error_messages import (
    FriendlyRule,
    details_tail,
    fit_io_redirect,
    friendly_from_rules,
    normalize_raw,
)


def friendly_io_message(action: str, filepath: str, exc: Exception) -> str:
    """Message for a file-I/O failure.

    ``action`` is the verb ("Load", "Open", "Save" or "Export");
    ``filepath`` is the file involved.
    """
    raw = str(exc).strip()
    name = os.path.basename(filepath) or filepath

    if isinstance(exc, FileNotFoundError) or "unable to open file" in raw.lower():
        if action in ("Save", "Export"):
            head = (
                f"Could not write {name!r}. The folder may not exist or is not "
                "writable — pick a different location."
            )
        elif not os.path.exists(filepath):
            head = f"File not found: {name!r}. Check the path and try again."
        else:
            head = f"Could not open {name!r} — it may not be a valid HDF5 file."
    elif "file signature not found" in raw.lower() or "not a valid" in raw.lower():
        head = f"{name!r} is not a valid HDF5 file."
    elif action == "Open" and isinstance(exc, ValueError):
        head = (
            f"{name!r} is not a valid Fluxdep v3 session. "
            "For a raw measurement file, use Add spectrum… instead."
        )
    elif "no frequency axis" in raw.lower():
        head = (
            f"{name!r} is not a 2D spectrum (no frequency axis). Add expects a "
            "device-value × frequency sweep."
        )
    else:
        head = f"{action} of {name!r} failed."

    return head + details_tail(raw, type(exc).__name__)


# Domain rules for friendly_fit_message — first match wins (substring on the
# lowercased raw error). Covers missing search inputs, the mirror-needs-sample_f
# transition error and the no-candidate search outcome.
_FIT_RULES: list[FriendlyRule] = [
    (lambda low: "no database path" in low, "Select a search DB before searching."),
    (
        lambda low: "no selected points" in low,
        "No points to fit — select points on a spectrum first.",
    ),
    (
        lambda low: "sample_f is required for mirror" in low,
        "The transitions include a 'mirror' category, which needs a non-zero "
        "sample_f. Set sample_f, or remove the mirror transitions.",
    ),
    (
        lambda low: "no parameters within the bounds explain" in low,
        "No parameters within these bounds explain the selected points. Check the "
        "points and transitions, or widen the bounds.",
    ),
    (
        lambda low: "no valid candidate" in low or "infeasible" in low,
        "No match found in the search DB for these bounds. Widen the EJ / EC / "
        "EL bounds (or pick a different preset) and search again.",
    ),
]


def friendly_fit_message(action: str, exc: Exception | str) -> str:
    """Message for a database-search failure.

    Pass "Search" as action and the exception or its worker-delivered message.
    File errors use the shared I/O translation; other errors use search advice.
    """
    raw = normalize_raw(exc)
    redirect = fit_io_redirect(exc, raw, friendly_io_message)
    if redirect is not None:
        return redirect
    fallback = type(exc).__name__ if isinstance(exc, Exception) else "error"
    return friendly_from_rules(action, raw, _FIT_RULES, fallback)
