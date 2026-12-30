"""Measure save, Data Preview and reading geometry for GUI-owned Figures.

Calls run on the Figure's owner thread. Size is temporarily pinned and restored
after rendering. Figures sent to agents use the reading geometry.
"""

from __future__ import annotations

import os.path

from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from zcu_tools.gui.plotting.figure_export import render_figure_png

# Fixed export geometry for SAVED images — full quality, independent of the GUI
# window size. The 4:3 canvas matches the preview geometry while providing enough
# physical area that labels do not dominate multi-panel figures.
SAVE_FIGSIZE: tuple[float, float] = (12.0, 9.0)  # 1800x1350 at dpi=150
SAVE_DPI: int = 150

# Data Preview uses the same logical canvas as the saved image so typography and
# layout are WYSIWYG, but rasterizes at 640x480 to keep gallery refresh lightweight.
DATA_PREVIEW_FIGSIZE: tuple[float, float] = SAVE_FIGSIZE
DATA_PREVIEW_DPI: float = 160.0 / 3.0

# The enlarged Data view rasterizes the same canvas at 1200x900.
DATA_READING_DPI: float = 100.0


def resolve_figure_path(path: str) -> str:
    """Make Matplotlib's implicit filename extension explicit before saving."""
    if os.path.splitext(path)[1].lstrip("."):
        return path
    return f"{path.rstrip('.')}.{rcParams['savefig.format']}"


def render_save_figure_png(fig: Figure) -> bytes:
    """Encode full-quality 12×9 inch/150 dpi PNG on the Figure owner thread.

    Return bytes without I/O or backend selection. Restore the displayed size
    even when Matplotlib raises; rendering errors propagate to the shared saver
    for member-scoped isolation.
    """
    return render_figure_png(fig, figsize=SAVE_FIGSIZE, dpi=SAVE_DPI)


def _render_data_png(fig: Figure, dpi: float) -> bytes:
    return render_figure_png(
        fig,
        figsize=SAVE_FIGSIZE,
        dpi=dpi,
        bbox_inches=Bbox.from_bounds(0, 0, *SAVE_FIGSIZE),
    )


def render_figure_preview_png(fig: Figure) -> bytes:
    """Render the full fixed-geometry Figure as a 640x480 Data Preview."""
    return _render_data_png(fig, DATA_PREVIEW_DPI)


def render_figure_reading_png(fig: Figure) -> bytes:
    """Render a fresh, full 12×9 inch Figure at DATA_READING_DPI for reading.

    Call on the Qt owner thread only. The reader fits the whole raster in its
    viewport. Canvas ownership and on-screen size stay unchanged. Rendering
    failures propagate; no file is read or written.
    """
    return _render_data_png(fig, DATA_READING_DPI)
