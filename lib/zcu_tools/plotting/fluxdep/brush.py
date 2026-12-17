"""Shared brush footprint styling for spectrum editors."""

from matplotlib.colors import to_rgba
from matplotlib.patches import Ellipse

from zcu_tools.analysis.fluxdep.stroke import BrushMode, BrushPoint

from .palette import TWOTONE_ERASE_COLOR, TWOTONE_SELECT_COLOR


def show_brush_cursor(
    cursor: Ellipse,
    point: BrushPoint | None,
    radius: tuple[float, float],
    mode: BrushMode,
) -> None:
    """Show the ellipse at point with the given axis-unit semiaxes, or hide it.

    Erase is a translucent red fill; Select is an unfilled blue ring. The
    caller attaches the ellipse and refreshes the canvas.
    """
    cursor.set_visible(point is not None)
    if point is None:
        return
    cursor.set_center((point.x, point.y))
    cursor.set_width(2 * radius[0])
    cursor.set_height(2 * radius[1])
    if mode == "erase":
        cursor.set_facecolor(to_rgba(TWOTONE_ERASE_COLOR, 0.35))
        cursor.set_edgecolor("none")
    else:
        cursor.set_facecolor("none")
        cursor.set_edgecolor(TWOTONE_SELECT_COLOR)
        cursor.set_linewidth(2.0)
