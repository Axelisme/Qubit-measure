"""Flux-Dependence Analysis shared kernel.

The public API here is intentionally small and notebook-neutral. Notebook and Qt
adapters should translate their UI events into these functions/classes instead of
owning duplicated domain rules.
"""

from __future__ import annotations

from .line_picker import (
    TwoLinePicker,
    find_best_mirror_position,
    fold_initial_lines,
)
from .line_state import (
    FluxPickInputs,
    FluxPickState,
    align_lines,
    find_common_mirror_position,
    mirror_loss_at,
    move_line,
    swap_lines,
)
from .native import NativeSpectrum, project_native_spectrum
from .onetone import (
    detect_peaks,
    max_dispersion_freq_index,
    onetone_peak_points,
    smoothed_slice,
)
from .processing import (
    OneToneBackground,
    cast2real_and_norm,
    contrast_limits,
    diff_mirror,
    downsample_points,
    onetone_background,
)
from .selection import (
    points_in_normalized_brush,
    toggle_near_mask,
)
from .stroke import (
    BrushPoint,
    BrushStroke,
    apply_grid_stroke,
    points_in_normalized_stroke,
)

__all__ = [
    "NativeSpectrum",
    "project_native_spectrum",
    "BrushPoint",
    "OneToneBackground",
    "BrushStroke",
    "apply_grid_stroke",
    "points_in_normalized_stroke",
    "FluxPickInputs",
    "FluxPickState",
    "TwoLinePicker",
    "align_lines",
    "cast2real_and_norm",
    "contrast_limits",
    "detect_peaks",
    "diff_mirror",
    "downsample_points",
    "find_best_mirror_position",
    "find_common_mirror_position",
    "fold_initial_lines",
    "max_dispersion_freq_index",
    "mirror_loss_at",
    "move_line",
    "onetone_background",
    "onetone_peak_points",
    "points_in_normalized_brush",
    "smoothed_slice",
    "swap_lines",
    "toggle_near_mask",
]
