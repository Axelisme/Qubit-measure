"""Picker snapshots for tests injecting synthetic native points."""

import numpy as np
from zcu_tools.analysis.fluxdep.onetone import OneTonePickState
from zcu_tools.analysis.fluxdep.twotone import TwoTonePickState
from zcu_tools.gui.app.fluxdep.state import FluxDepState


def synthetic_pick_state(
    state: FluxDepState, name: str
) -> OneTonePickState | TwoTonePickState:
    """Use default tools for the test spectrum; the caller provides its points."""
    entry = state.get_spectrum(name)
    if entry.spec_type == "OneTone":
        return OneTonePickState(threshold=1.0, peak_indices=())
    return TwoTonePickState(mask=np.ones(entry.raw["signals"].shape, dtype=np.bool_))
