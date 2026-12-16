"""Raw-grid region seeds for synthetic fluxdep fixtures."""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from zcu_tools.gui.app.fluxdep.state import FluxDepState


def full_regions(
    state: FluxDepState,
    *,
    erased: Mapping[str, Sequence[tuple[int, int]]] | None = None,
) -> dict[str, NDArray[np.bool_]]:
    """Select all cells for spectra with points, except the supplied grid indices."""
    regions = {
        name: np.ones(
            (entry.raw["dev_values"].size, entry.raw["freqs"].size), dtype=np.bool_
        )
        for name, entry in state.spectrums.items()
        if entry.point_count
    }
    if erased is not None:
        for name, cells in erased.items():
            for row, col in cells:
                regions[name][row, col] = False
    return regions
