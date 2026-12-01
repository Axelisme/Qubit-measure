"""Dialog naming contract shared by the measure window and its registry.

``DialogName`` identifies dialogs opened by the measure GUI
and the key ``MainWindow.open_dialog`` uses for its named-dialog registry.
``MainDialogRegistry`` owns the per-name factory that builds or reuses a
``QDialog`` for a toolbar click or the app's ``after_show`` hook.

Named dialogs use non-modal ``show()``, not window-modal ``open()``, so the Qt
event loop can keep serving other UI and RPC work while a dialog is visible.
Most dialogs use ``WA_DeleteOnClose`` + ``finished`` cleanup; expensive
persistent dialogs can instead hide on close and stay cached in the registry.
"""

from __future__ import annotations

from enum import Enum


class DialogName(str, Enum):
    """Stable identifiers for the measure window's named dialogs."""

    ENTRY = "entry"
    SOC = "soc"
    DEVICE = "device"
    PREDICTOR = "predictor"
    FAST_DRAG_DESIGNER = "fast_drag_designer"
    INSPECT = "inspect"
    ARB_WAVEFORM = "arb_waveform"


__all__ = ["DialogName"]
